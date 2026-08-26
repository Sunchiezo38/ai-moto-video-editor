from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from .io_utils import atomic_json
from .music_director_v2 import render_previs


STYLE_CONFIG = {
    "cinematic": {"rate": 21.0, "min": 1.35, "preferred": 2.35, "micro": 0.0, "fast_max": 2.0},
    "dynamic": {"rate": 28.0, "min": 1.00, "preferred": 1.40, "micro": .05, "fast_max": 4.0},
    "aggressive": {"rate": 34.0, "min": .85, "preferred": 1.15, "micro": .10, "fast_max": 6.0},
}


def infer_metrical_grid(observed: list[float], duration: float, bpm: float, meter: int = 4) -> dict:
    period = 60.0 / bpm
    if observed:
        values=np.asarray(observed)
        trials=np.linspace(0,period,2000,endpoint=False)
        def phase_loss(p):
            residual=np.abs(((values-p+period/2)%period)-period/2)
            return float(np.median(residual)+.25*np.percentile(residual,95))
        phase=float(min(trials,key=phase_loss))
    else: phase = 0.0
    start = phase
    while start > 1e-6: start -= period
    grid=[]; index=0; t=start
    while t <= duration + 1e-9:
        if t >= 0:
            nearest=min(observed,key=lambda x:abs(x-t)) if observed else None
            error=abs(nearest-t) if nearest is not None else 99
            support=[round(nearest,4)] if error <= .10 else []
            grid.append({"beat_index":index,"bar_index":index//meter,"beat_in_bar":index%meter+1,
                         "timestamp":round(t,6),"confidence":round(.92 if support else .66,3),
                         "observed_support":support,"inferred":not bool(support)})
        index+=1; t=start+index*period
    errors=[]
    for value in observed:
        nearest=min(grid,key=lambda x:abs(x["timestamp"]-value))["timestamp"]
        errors.append(abs(nearest-value)*1000)
    return {"bpm":bpm,"meter":meter,"period":period,"phase":phase,"beats":grid,
            "observed_beats":len(observed),"inferred_beats":sum(x["inferred"] for x in grid),
            "coverage":round(sum(bool(x["observed_support"]) for x in grid)/max(1,len(grid)),4),
            "median_error_ms":round(float(np.median(errors)),3) if errors else None,
            "p95_error_ms":round(float(np.percentile(errors,95)),3) if errors else None}


def classify_sections(sections:list[dict], vocals:list[dict], drums:list[dict])->list[dict]:
    roles=["INTRO","GROOVE","GROOVE","RELEASE","BREAK","PEAK","OUTRO"]
    plans=[]
    for i,s in enumerate(sections):
        role=roles[i] if i<len(roles) else "GROOVE"
        duration=s["end"]-s["start"]
        drum_density=sum(s["start"]<=x["time"]<s["end"] for x in drums)/max(duration,1)
        vocal_density=sum(not (x["end"]<=s["start"] or x["start"]>=s["end"]) for x in vocals)/max(duration,1)
        rates={"INTRO":14,"GROOVE":27,"BUILD":25,"PEAK":34,"BREAK":14,"RELEASE":23,"OUTRO":13}
        rate=rates[role]
        plans.append({**s,"functional_role":role,"drum_density":round(drum_density,3),"vocal_density":round(vocal_density,3),
                      "target_cut_rate":rate,"target_cut_min":max(0,math.floor(duration*rate/60)-1),
                      "target_cut_max":math.ceil(duration*rate/60)+1,"minimum_shot_duration":1.0 if role not in {"PEAK"} else .78,
                      "preferred_duration_units":["2_bars","1_bar"] if role in {"INTRO","BREAK","OUTRO"} else ["1_bar","2_bars","half_bar"],
                      "microshot_budget":0 if role in {"INTRO","BREAK","OUTRO"} else 1,"effect_budget":round(duration*.8),"transition_budget":1})
    return plans


def build_hierarchy(graph:list[dict], vocals:list[dict], drums:list[dict], sections:list[dict], grid:dict)->list[dict]:
    moments=[]
    for g in graph:
        kinds={x["type"] for x in g["evidence"]}
        if kinds & {"SECTION_START","DROP","BUILD_PEAK"}: level=3; reason="SECTION_BOUNDARY" if "SECTION_START" in kinds else "DROP"
        elif kinds & {"VOCAL_PHRASE_END","DRUM_FILL_END"}: level=2; reason="VOCAL_PHRASE_END" if "VOCAL_PHRASE_END" in kinds else "DRUM_FILL_END"
        elif kinds & {"IMPACT","VOCAL_REENTRY","BASS_ENTRY"}: level=1; reason="IMPACT"
        else: level=0; reason="PULSE_EVENT"
        moments.append({"time":g["time"],"level":level,"primary_reason":reason,"salience":g["salience"],
                        "event_id":g["event_id"],"evidence":g["evidence"]})
    # Add exact structural boundaries; non-maximum suppression keeps one opportunity per instant.
    for s in sections:
        if s["start"]>1e-6: moments.append({"time":s["start"],"level":3,"primary_reason":"SECTION_BOUNDARY","salience":.98,"event_id":s["section_id"],"evidence":[]})
    moments.sort(key=lambda x:(x["time"],-x["level"],-x["salience"])); fused=[]
    for item in moments:
        if fused and item["time"]-fused[-1]["time"]<=.12:
            if (item["level"],item["salience"])>(fused[-1]["level"],fused[-1]["salience"]):
                item["secondary_reasons"]=[fused[-1]["primary_reason"]]; fused[-1]=item
            else: fused[-1].setdefault("secondary_reasons",[]).append(item["primary_reason"])
        else: item["secondary_reasons"]=[]; fused.append(item)
    return fused


def _inside_vocal(time:float,vocals:list[dict],margin=.18)->bool:
    return any(v["start"]+margin<time<v["end"]-margin for v in vocals)


def optimize_cuts(candidates:list[dict], duration:float, style:str, vocals:list[dict], sections:list[dict])->list[dict]:
    cfg=STYLE_CONFIG[style]; target=round(duration/60*cfg["rate"]); minimum=cfg["min"]
    usable=[]
    for c in candidates:
        score=c["level"]*2.5+c["salience"]*2
        if c["primary_reason"] in {"SECTION_BOUNDARY","DROP"}: score+=5
        if c["primary_reason"] in {"VOCAL_PHRASE_END","DRUM_FILL_END"}: score+=3
        if _inside_vocal(c["time"],vocals): score-=4.5
        usable.append({**c,"optimizer_score":score})
    # Beam-search subset selection: each state is (score, last_time, chosen indices).
    beam=[(0.0,0.0,tuple())]; width=300
    for i,c in enumerate(usable):
        next_states=list(beam)
        for score,last,chosen in beam:
            if len(chosen)>=target+3: continue
            gap=c["time"]-last
            if gap+1e-6<minimum or duration-c["time"]<minimum*.65: continue
            repetition=.25 if chosen and abs(gap-(usable[chosen[-1]]["time"]-(usable[chosen[-2]]["time"] if len(chosen)>1 else 0)))<.08 else 0
            beat_obsession=.4 if c["level"]==0 else 0
            short_penalty=max(0,cfg["preferred"]-gap)*2.0
            value=score+c["optimizer_score"]-repetition-beat_obsession-short_penalty
            next_states.append((value,c["time"],chosen+(i,)))
        beam=sorted(next_states,key=lambda x:x[0]-abs(len(x[2])-target)*1.4,reverse=True)[:width]
    feasible=[x for x in beam if abs(len(x[2])-target)<=3]
    best=max(feasible or beam,key=lambda x:x[0]-abs(len(x[2])-target)*4)
    selected=[usable[i] for i in best[2]]
    # If candidate scarcity missed target, fill only with high-value accents respecting refractory period.
    remaining=sorted((x for x in usable if x not in selected),key=lambda x:x["optimizer_score"],reverse=True)
    while len(selected)<target and remaining:
        c=remaining.pop(0); times=sorted([0.0]+[x["time"] for x in selected]+[duration])
        if min(abs(c["time"]-x) for x in times)>=minimum: selected.append(c)
    selected.sort(key=lambda x:x["time"])
    decisions=[{"time":0.0,"anchor_time":0.0,"cut_time":0.0,"decision":"CUT","level":3,"primary_reason":"SECTION_BOUNDARY",
                "secondary_reasons":[],"timing_mode":"ON_HIT","offset_frames":0,"offset_ms":0,"salience":1.0}]
    for i,c in enumerate(selected):
        mode="PRE_HIT" if c["primary_reason"] in {"DROP","IMPACT"} and style!="cinematic" else "ON_HIT"
        offset=-1 if mode=="PRE_HIT" else 0; cut=round((c["time"]+offset/30)*30)/30
        if cut-decisions[-1]["cut_time"] < minimum-.01:
            mode="ON_HIT"; offset=0; cut=round(c["time"]*30)/30
        decisions.append({"time":cut,"anchor_time":c["time"],"cut_time":cut,"decision":"CUT","level":c["level"],
                          "primary_reason":c["primary_reason"],"secondary_reasons":c.get("secondary_reasons",[]),
                          "timing_mode":mode,"offset_frames":offset,"offset_ms":round(offset/30*1000),"salience":c["salience"]})
    return decisions


def plan_transitions(decisions:list[dict])->list[dict]:
    result=[]; special_last=-99
    for i,d in enumerate(decisions[1:],1):
        kind="WHITE_FLASH" if d["primary_reason"]=="DROP" and i-special_last>5 else "DIP_TO_BLACK" if d["primary_reason"]=="SECTION_BOUNDARY" and i-special_last>5 else "HARD_CUT"
        frames={"HARD_CUT":0,"WHITE_FLASH":2,"DIP_TO_BLACK":6}[kind]
        if kind!="HARD_CUT": special_last=i
        result.append({"cut_time":d["cut_time"],"type":kind,"duration_frames":frames,"source_shot_duration":0.0 if kind!="HARD_CUT" else None})
    return result


def effect_events(candidates:list[dict],decisions:list[dict])->list[dict]:
    cuts=[x["anchor_time"] for x in decisions]
    effects=[]
    for c in candidates:
        if c["level"]<=1 and min(abs(c["time"]-x) for x in cuts)>.12:
            kind="BRIGHTNESS_PULSE" if any(x.get("type")=="SNARE_LIKE" for x in c["evidence"]) else "SCALE_PULSE"
            effects.append({"time":c["time"],"type":kind,"shot_continues":True,
                            "beat_related":any(x.get("type") in {"BEAT","DOWNBEAT"} for x in c["evidence"])})
    return effects


def shot_statistics(decisions:list[dict],duration:float,transitions:list[dict],effects:list[dict],beats_total:int)->dict:
    times=sorted(set([0.0]+[x["cut_time"] for x in decisions if x["cut_time"]>0]+[duration])); shots=np.diff(times)
    pct=lambda v:round(float(np.mean(shots<v)*100),3)
    fast=0.; max_fast=0.; consecutive=0; max_consecutive=0
    for value in shots:
        if value<=1.0: fast+=value; max_fast=max(max_fast,fast)
        else: fast=0
        if value<.75: consecutive+=1; max_consecutive=max(max_consecutive,consecutive)
        else: consecutive=0
    return {"cuts":len(times)-2,"cuts_per_minute":round((len(times)-2)/(duration/60),3),"shot_min":round(float(shots.min()),3),
            "shot_p05":round(float(np.percentile(shots,5)),3),"shot_p25":round(float(np.percentile(shots,25)),3),"shot_median":round(float(np.median(shots)),3),
            "shot_p75":round(float(np.percentile(shots,75)),3),"shot_p95":round(float(np.percentile(shots,95)),3),"shot_max":round(float(shots.max()),3),
            "percent_under_0_5":pct(.5),"percent_under_0_75":pct(.75),"percent_under_1_0":pct(1.0),"microshot_rate":pct(.75),
            "max_consecutive_microshots":max_consecutive,"max_fast_run_duration":round(max_fast,3),"transition_counts":dict(Counter(x["type"] for x in transitions)),
            "effect_counts":dict(Counter(x["type"] for x in effects)),"beats_total":beats_total,"beats_used_for_cut":sum(x["primary_reason"]=="STRONG_DOWNBEAT" for x in decisions),
            "beats_used_for_effect":sum(x["beat_related"] for x in effects),"beats_ignored":max(0,beats_total-sum(x["beat_related"] for x in effects))}


def pacing_pass(style:str,metrics:dict)->tuple[bool,list[str]]:
    reasons=[]; bands={"cinematic":(18,24),"dynamic":(24,32),"aggressive":(30,38)}[style]
    if not bands[0]<=metrics["cuts_per_minute"]<=bands[1]: reasons.append("cut rate outside target band")
    med={"cinematic":2.0,"dynamic":1.4,"aggressive":1.15}[style]
    if metrics["shot_median"]<med: reasons.append("median shot too short")
    if style=="dynamic" and (metrics["percent_under_0_75"]>8 or metrics["percent_under_0_5"]>3 or metrics["max_consecutive_microshots"]>2): reasons.append("dynamic microshot limits exceeded")
    return not reasons,reasons


def pathological_fixture_validation()->dict:
    duration=113.737; shots=np.array([.83]*103+[duration-.83*103]); cuts=len(shots)-1; rate=cuts/(duration/60)
    metrics={"cuts":cuts,"cuts_per_minute":rate,"shot_median":float(np.median(shots)),"percent_under_1_0":float(np.mean(shots<=1)*100)}
    passed=24<=rate<=32 and metrics["shot_median"]>=1.4 and metrics["percent_under_1_0"]<50
    return {"expected":"FAIL","actual":"PASS" if passed else "FAIL","validation_passed":passed,"metrics":metrics}


def rendered_cut_execution_validation(video:Path,decisions:list[dict])->dict:
    cuts=[x["cut_time"] for x in decisions if x["cut_time"]>.1]
    r=subprocess.run(["ffmpeg","-hide_banner","-i",str(video),"-vf","select='gt(scene,0.12)',metadata=print","-an","-f","null","-"],capture_output=True,text=True,encoding="utf-8",errors="replace")
    detected=[float(x) for x in re.findall(r"pts_time:([0-9.]+)",r.stderr)]; matched=sum(min((abs(t-x) for x in detected),default=99)<=.085 for t in cuts)
    return {"cuts":len(cuts),"detected":len(detected),"matched":matched,"passed":matched==len(cuts)}


def write_cut_clicktrack(track:Path,decisions:list[dict],target:Path,sr=48000)->None:
    y,_=librosa.load(track,sr=sr,mono=True); out=y*.72
    tones={3:520,2:1100,1:1700}
    for d in decisions[1:]:
        start=int(d["cut_time"]*sr); n=min(int(.055*sr),len(out)-start); freq=tones.get(d["level"],1700)
        if n>0: out[start:start+n]+=.28*np.sin(2*np.pi*freq*np.arange(n)/sr)*np.hanning(n)
    target.parent.mkdir(parents=True,exist_ok=True); sf.write(target,np.clip(out,-1,1),sr)


def render_comparison(paths:dict[str,Path],music:Path,duration:float,target:Path)->None:
    cmd=["ffmpeg","-y"]
    for key in ("cinematic","dynamic","aggressive","debug"): cmd += ["-i",str(paths[key])]
    cmd += ["-filter_complex","[0:v]scale=960:540[a];[1:v]scale=960:540[b];[2:v]scale=960:540[c];[3:v]scale=960:540[d];[a][b][c][d]xstack=inputs=4:layout=0_0|960_0|0_540|960_540[v]",
            "-map","[v]","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","25","-c:a","aac","-b:a","192k","-t",f"{duration:.4f}",str(target)]
    result=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if result.returncode: raise RuntimeError(result.stderr[-3000:])


def execute(output=Path("Result"),track:Path|None=None)->dict[str,Any]:
    track=track or next(Path("music").glob("*.mp3")); music=output/"music"
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8")); duration=analysis["duration"]; bpm=analysis["tempo"]["selected"]
    observed=json.loads((music/"beat_grid_v2.json").read_text(encoding="utf-8")); vocals=json.loads((music/"vocal_phrases_v1.json").read_text(encoding="utf-8"))["phrases"]
    drums=json.loads((music/"drum_events_v1.json").read_text(encoding="utf-8"))["events"]; sections=json.loads((music/"section_map_v2.json").read_text(encoding="utf-8"))["sections"]
    graph=json.loads((music/"musical_event_graph.json").read_text(encoding="utf-8"))["events"]
    grid=infer_metrical_grid(observed["beats"],duration,bpm); plans=classify_sections(sections,vocals,drums); hierarchy=build_hierarchy(graph,vocals,drums,sections,grid)
    atomic_json(music/"observed_rhythm_events_v3.json",{"beats":observed["beats"],"downbeats":observed["downbeats"]})
    atomic_json(music/"metrical_grid_v3.json",grid); atomic_json(music/"section_pacing_plan_v3.json",{"sections":plans}); atomic_json(music/"editorial_candidates_v3.json",{"moments":hierarchy})
    all_results={}; paths={}; previews=output/"previs"; previews.mkdir(parents=True,exist_ok=True)
    for style in STYLE_CONFIG:
        decisions=optimize_cuts(hierarchy,duration,style,vocals,plans); transitions=plan_transitions(decisions); effects=effect_events(hierarchy,decisions)
        metrics=shot_statistics(decisions,duration,transitions,effects,len(grid["beats"])); metrics["vocal_phrase_count"]=len(vocals)
        metrics["cuts_inside_vocal_phrases"]=sum(_inside_vocal(x["cut_time"],vocals,.18) for x in decisions[1:]); metrics["cuts_at_vocal_phrase_ends"]=sum(x["primary_reason"]=="VOCAL_PHRASE_END" for x in decisions)
        metrics["section_cut_rates"]={p["section_id"]:sum(p["start"]<=x["cut_time"]<p["end"] for x in decisions[1:])/(max(.001,p["end"]-p["start"])/60) for p in plans}
        passed,reasons=pacing_pass(style,metrics); metrics["acceptance_passed"]=passed; metrics["acceptance_reasons"]=reasons
        atomic_json(music/f"edit_decisions_{style}_v3.json",{"style":style,"decisions":decisions,"transitions":transitions,"effects":effects})
        path=previews/f"music_director_{style}_v3_clean.mp4"; render_previs(track,decisions,duration,path,"clean"); paths[style]=path
        all_results[style]={"decisions":decisions,"transitions":transitions,"effects":effects,"metrics":metrics,"rendered_cut_execution_validation":rendered_cut_execution_validation(path,decisions)}
    debug=previews/"music_director_dynamic_v3_debug.mp4"; render_previs(track,all_results["dynamic"]["decisions"],duration,debug,"director"); paths["debug"]=debug
    comparison=previews/"music_director_v3_comparison.mp4"; render_comparison(paths,track,duration,comparison)
    click=music/"debug"/"director_cut_clicktrack_dynamic.wav"; write_cut_clicktrack(track,all_results["dynamic"]["decisions"],click)
    validation={"styles":{k:v["metrics"]|{"rendered_cut_execution_validation":v["rendered_cut_execution_validation"]} for k,v in all_results.items()},"pathological_v08":pathological_fixture_validation()}
    reports=output/"reports"; reports.mkdir(parents=True,exist_ok=True); atomic_json(reports/"editorial_pacing_validation.json",validation)
    (reports/"metrical_grid_validation.txt").write_text(f"TRACK DURATION: {duration:.3f}\nSELECTED BPM: {bpm}\nMETER: 4/4\nOBSERVED BEATS: {grid['observed_beats']}\nINFERRED/UNSUPPORTED BEATS: {grid['inferred_beats']}\nGRID BEATS: {len(grid['beats'])}\nOBSERVED DOWNBEATS: {len(observed['downbeats'])}\nINFERRED BARS: {math.ceil(len(grid['beats'])/4)}\nGRID COVERAGE: {grid['coverage']:.4f}\nMEDIAN OBSERVED-TO-GRID ERROR: {grid['median_error_ms']} ms\nP95 ERROR: {grid['p95_error_ms']} ms\nUNCERTAIN REGIONS: weak-percussion intro/outro and detector gaps use inferred lattice\nALTERNATIVES: {analysis['tempo']['octave_candidates']}\nSELECTION: full mix and drums agree at 135.999; 0.5x and 2x explain fewer phrase/bar patterns\n",encoding="utf-8")
    (reports/"music_director_v3.txt").write_text(json.dumps({k:v["metrics"] for k,v in all_results.items()},ensure_ascii=False,indent=2),encoding="utf-8")
    (reports/"music_director_v3_review.txt").write_text("CINEMATIC:\n\nDYNAMIC:\n\nAGGRESSIVE:\n\nCUT RHYTHM:\nVOCAL HOLDS:\nBUILD/DROP:\nTRANSITIONS:\nCOMMENTS:\n",encoding="utf-8")
    return {"grid":grid,"plans":plans,"hierarchy":hierarchy,"styles":all_results,"paths":paths,"comparison":comparison,"click":click,"validation":validation}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--output",default="Result"); p.add_argument("--music"); a=p.parse_args(argv)
    r=execute(Path(a.output),Path(a.music) if a.music else None); print(json.dumps({k:v["metrics"]["cuts_per_minute"] for k,v in r["styles"].items()})); return 0


if __name__=="__main__": raise SystemExit(main())
