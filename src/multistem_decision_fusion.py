from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from .io_utils import atomic_json


EVIDENCE_MAP = {
    "VOCAL_PHRASE_END": "vocal_phrase_end", "VOCAL_PHRASE_START": "vocal_phrase_start",
    "VOCAL_START": "vocal_phrase_start", "DOWNBEAT": "downbeat", "BEAT": "beat",
    "IMPACT": "drum_impact", "DRUM_FILL_END": "drum_fill_end", "KICK_LIKE": "kick",
    "SNARE_LIKE": "snare", "PERC_HIT": "percussion", "BASS_ENTRY": "bass_entry",
    "BASS_HIT": "bass_hit", "SECTION_START": "section_boundary", "DROP": "drop",
    "BUILD_PEAK": "build_peak", "TEXTURE_CHANGE": "texture_change", "RISER_PEAK": "riser"
}


def load_config(path: Path = Path("config/edit_decision_fusion_v1.json")) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_evidence(item: dict) -> tuple[str, str]:
    key=EVIDENCE_MAP.get(item.get("type"),item.get("type","").lower())
    source=item.get("source", "structure" if key in {"section_boundary","drop","build_peak"} else "full_mix")
    return key,source


def fuse_candidate_moments(events:list[dict],sections:list[dict],grid:dict,config:dict)->list[dict]:
    raw=[]
    for event in events:
        for evidence in event.get("evidence",[]):
            key,source=_canonical_evidence(evidence)
            if key in {"beat"} and evidence.get("strength",0)<.5: continue
            raw.append({"time":float(evidence.get("time",event["time"])),"key":key,"source":source,
                        "strength":float(evidence.get("strength",event.get("salience",.5))),"original":evidence})
    for section in sections[1:]:
        raw.append({"time":section["start"],"key":"section_boundary","source":"structure","strength":.95,
                    "original":{"type":"SECTION_START","time":section["start"],"source":"structure","strength":.95}})
    # Required intro pacing candidates are deliberate, not invented stem events.
    intro_end=sections[0]["end"]
    t=2.4
    while t<intro_end-.8:
        raw.append({"time":t,"key":"pacing","source":"director","strength":.72,"original":{"type":"PACING","time":t,"source":"director","strength":.72}}); t+=2.4
    for beat in grid["beats"]:
        if beat["timestamp"]>=intro_end and beat["beat_in_bar"]==1 and beat["bar_index"]%2==0:
            raw.append({"time":beat["timestamp"],"key":"pacing","source":"director","strength":.55,
                        "original":{"type":"PACING_ARC","time":beat["timestamp"],"source":"director","strength":.55}})
    raw.sort(key=lambda x:x["time"]); clusters=[]
    windows=config["fusion_windows_ms"]
    for item in raw:
        tol=windows.get(item["key"],windows["default"])/1000
        if not clusters or item["time"]-clusters[-1][-1]["time"]>tol: clusters.append([item])
        else: clusters[-1].append(item)
    candidates=[]
    for i,cluster in enumerate(clusters):
        weights=[max(.05,x["strength"]) for x in cluster]; time=float(np.average([x["time"] for x in cluster],weights=weights))
        section=next((s for s in sections if s["start"]<=time<s["end"]),sections[-1])
        nearest=min(grid["beats"],key=lambda x:abs(x["timestamp"]-time))
        evidence={}
        for item in cluster:
            current=evidence.get(item["key"])
            if current is None or item["strength"]>current["strength"]:
                evidence[item["key"]]={"present":True,"time":round(item["time"],4),"strength":round(item["strength"],4),"source":item["source"]}
        for key in ("vocal_phrase_end","drum_impact","downbeat","bass_entry","texture_change","section_boundary","drop","drum_fill_end"):
            evidence.setdefault(key,{"present":False,"strength":0.0})
        sources={x["source"] for x in cluster if x["source"] in {"vocals","drums","bass","other","full_mix","structure"} and x["strength"]>=.45}
        quality=sum(max(x["strength"] for x in cluster if x["source"]==s) for s in sources)/max(1,len(sources))
        agreement=min(1,len(sources)/4)*quality
        candidates.append({"candidate_id":f"cand_{i+1:04}","time":round(time,4),
            "context":{"section":section["section_id"],"functional_role":section.get("functional_role",section.get("label","GROOVE")).upper(),
                       "bar_index":nearest["bar_index"],"beat_in_bar":nearest["beat_in_bar"]},
            "evidence":evidence,"multistem_agreement_score":round(agreement,4),"supporting_stems":sorted(sources),
            "supporting_stem_count":len(sources),"supporting_evidence_count":len(cluster),"raw_evidence":[x["original"] for x in cluster]})
    return candidates


def vocal_context(time:float,phrases:list[dict])->dict:
    active=next((p for p in phrases if p["start"]+.12<time<p["end"]-.12),None)
    near_end=next((p for p in phrases if abs(time-p["end"])<=.20),None)
    return {"active":active is not None,"phrase_id":active["phrase_id"] if active else None,"near_end":near_end is not None}


def decide_edit_action(candidate:dict,state:dict,config:dict)->dict:
    """Pure editorial utility function. It does not mutate state or render."""
    e=candidate["evidence"]; w=config["weights"]; age=candidate["time"]-state["last_cut_time"]
    strength=lambda key:float(e.get(key,{}).get("strength",0))
    structural=w["section_boundary"]*strength("section_boundary")+w["drop"]*strength("drop")
    phrase=w["vocal_phrase_end"]*strength("vocal_phrase_end")+w["drum_fill_end"]*strength("drum_fill_end")
    rhythm=w["downbeat"]*strength("downbeat")+w["drum_impact"]*strength("drum_impact")
    weight=w["bass_entry"]*strength("bass_entry"); texture=w["texture_change"]*strength("texture_change")
    multi=w["multistem_agreement"]*candidate["multistem_agreement_score"]
    cut=structural+phrase+rhythm+weight+texture+multi
    if candidate["supporting_stem_count"]<=1 and not strength("section_boundary") and not strength("pacing"): cut-=.8
    if state["vocal_active"] and not state["near_vocal_end"]: cut-=1.15
    if age<config["normal_min_shot_seconds"]: cut-=2.0
    if state["same_reason_repeat"]: cut-=.35
    if strength("pacing") and age>=2.0: cut+=2.6
    pacing_promoted=age>=2.7
    if pacing_promoted and structural<.5: cut+=.75
    effect=max(strength("kick"),strength("snare"),strength("percussion"),strength("drum_impact"),strength("bass_entry"),strength("riser"))
    effect += .25 if candidate["supporting_stem_count"]==1 else .05
    if candidate["time"]-state["last_effect_time"]<config["effect_refractory_seconds"]: effect-=.9
    hold=.25+(1.2 if state["vocal_active"] and not state["near_vocal_end"] else 0)+(.5 if age<config["preferred_min_shot_seconds"] else 0)
    transition=structural+strength("build_peak")*.7+strength("bass_entry")*.5+strength("drum_impact")*.3
    if age<config["normal_min_shot_seconds"]: transition-=1.8
    ignore=.45+(.6 if max(cut,effect,transition)<.65 else 0)+(.35 if strength("beat") and candidate["supporting_stem_count"]<=1 else 0)
    utilities={"cut":cut,"hold":hold,"effect":effect,"transition":transition,"ignore":ignore}
    action=max(utilities,key=utilities.get).upper()
    # Structural reset/drop is one combined TRANSITION action and advances the single shot timeline.
    if transition>=cut-.05 and transition>=1.05: action="TRANSITION"
    elif cut>=.70: action="CUT"
    elif effect>=.72: action="EFFECT_ONLY"
    elif hold>=ignore: action="HOLD"
    else: action="IGNORE"
    reasons=sorted((k.upper() for k,v in e.items() if isinstance(v,dict) and v.get("present") and v.get("strength",0)>=.45),
                   key=lambda k:-e[k.lower()]["strength"] if k.lower() in e else 0)
    if action=="CUT" and pacing_promoted: reasons.append("PACING_ARC")
    # Search -2..+2 frames around the fused event using evidence proximity.
    best_frame=0; best_score=-1e9
    offsets=[0] if strength("pacing") and not any(strength(k) for k in ("vocal_phrase_end","drum_impact","downbeat","section_boundary")) else range(-2,3)
    for offset in offsets:
        t=round((candidate["time"]+offset/30)*30)/30
        timing=0
        for key,factor in (("vocal_phrase_end",1.2),("drum_impact",1.0),("downbeat",1.0),("section_boundary",1.1)):
            if e.get(key,{}).get("present"): timing-=abs(t-e[key]["time"])*factor
        if timing>best_score: best_score=timing; best_frame=offset
    selected=round((candidate["time"]+best_frame/30)*30)/30 if action in {"CUT","TRANSITION"} else candidate["time"]
    return {"action":action,"utilities":{k:round(float(v),4) for k,v in utilities.items()},"reason":reasons or ["WEAK_EVENT"],
            "selected_time":selected,"candidate_time":candidate["time"],"offset_frames":best_frame if action in {"CUT","TRANSITION"} else 0,
            "rejected_actions":sorted((k.upper() for k in utilities if k.upper()!=action),key=lambda k:utilities[k.lower()],reverse=True)}


def _effect_type(candidate:dict)->str:
    e=candidate["evidence"]
    if e.get("snare",{}).get("present") or e.get("drum_impact",{}).get("present"): return "BRIGHTNESS_PULSE"
    if e.get("bass_entry",{}).get("present") or e.get("bass_hit",{}).get("present"): return "ZOOM_PULSE"
    if e.get("kick",{}).get("present"): return "SCALE_PULSE"
    if e.get("riser",{}).get("present"): return "SLOW_SCALE"
    return "LINE_PULSE"


def _transition_type(candidate:dict)->str:
    e=candidate["evidence"]; role=candidate["context"]["functional_role"]
    if e.get("drop",{}).get("present") or (e.get("bass_entry",{}).get("present") and e.get("section_boundary",{}).get("present")): return "WHITE_FLASH"
    if role in {"BREAK","OUTRO","RELEASE"}: return "DIP_TO_BLACK"
    return "CROSSFADE"


def run_state_machine(candidates:list[dict],phrases:list[dict],config:dict,duration:float)->tuple[list[dict],list[dict]]:
    state={"last_cut_time":0.0,"last_effect_time":-99.0,"recent_cut_reasons":[],"current_section":None,"microburst_active":False,"section_cut_budget_remaining":12}
    timeline=[]; logs=[]
    for candidate in candidates:
        vocal=vocal_context(candidate["time"],phrases); main_reason=max(candidate["evidence"],key=lambda k:candidate["evidence"][k].get("strength",0) if isinstance(candidate["evidence"][k],dict) else 0)
        snapshot={**state,"current_shot_age":round(candidate["time"]-state["last_cut_time"],4),"vocal_active":vocal["active"],"near_vocal_end":vocal["near_end"],
                  "same_reason_repeat":bool(state["recent_cut_reasons"] and state["recent_cut_reasons"][-1]==main_reason)}
        decision=decide_edit_action(candidate,snapshot,config)
        action=decision["action"]
        if action in {"CUT","TRANSITION"}:
            # Guard again after timing offset selection.
            if decision["selected_time"]-state["last_cut_time"]<config["normal_min_shot_seconds"]-.02:
                action="HOLD"; decision["action"]="HOLD"; decision["reason"].append("REFRACTORY_OVERRIDE")
            else:
                state["last_cut_time"]=decision["selected_time"]; state["recent_cut_reasons"]=(state["recent_cut_reasons"]+[main_reason])[-4:]
        if action=="EFFECT_ONLY": state["last_effect_time"]=candidate["time"]
        item={"time":decision["selected_time"],"candidate_id":candidate["candidate_id"],"action":action,"reason":decision["reason"],
              "candidate_time":candidate["time"],"offset_frames":decision["offset_frames"]}
        if action=="EFFECT_ONLY": item["effect"]=_effect_type(candidate)
        if action=="TRANSITION": item["transition"]=_transition_type(candidate)
        timeline.append(item); logs.append({**candidate,"utilities":decision["utilities"],"state":snapshot,"decision":action,
                                            "selected_time":decision["selected_time"],"offset_frames":decision["offset_frames"],
                                            "reason":decision["reason"],"rejected_actions":decision["rejected_actions"]})
        state["current_section"]=candidate["context"]["section"]
    return timeline,logs


def _run(cmd:list[str])->None:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode: raise RuntimeError(r.stderr[-4000:])


def render_simple_previs(track:Path,timeline:list[dict],duration:float,target:Path,debug:bool=False)->None:
    boundaries=sorted(set([0.0]+[x["time"] for x in timeline if x["action"] in {"CUT","TRANSITION"}]+[duration]))
    boundaries=[round(max(0,min(duration,x))*30)/30 for x in boundaries]; target.parent.mkdir(parents=True,exist_ok=True)
    work=target.parent/(target.stem+"_segments"); work.mkdir(parents=True,exist_ok=True); palette=["16213e","e94560","0f3460","2a9d8f","f4a261","6a4c93","0077b6","d62828"]
    segments=[]
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        frames=max(1,round((b-a)*30)); path=work/f"shot_{i:03}.mp4"
        _run(["ffmpeg","-y","-f","lavfi","-i",f"color=c=0x{palette[i%len(palette)]}:s=640x360:r=30","-frames:v",str(frames),"-an","-c:v","libx264","-threads","2","-preset","ultrafast","-crf","24","-pix_fmt","yuv420p",str(path)]); segments.append(path)
    listing=work/"concat.txt"; listing.write_text("\n".join("file '"+str(x.resolve()).replace("'","'\\''")+"'" for x in segments)+"\n",encoding="utf-8")
    base=work/"base.mp4"; _run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-an","-c","copy",str(base)])
    filters=[]
    for item in timeline:
        t=item["time"]
        if item["action"] in {"EFFECT_ONLY","VISIBLE_EFFECT","SUBTLE_RESPONSE"}:
            alpha=.24 if item["action"] in {"EFFECT_ONLY","VISIBLE_EFFECT"} else .10
            duration_effect=.07 if item["action"] in {"EFFECT_ONLY","VISIBLE_EFFECT"} else .035
            filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=white@{alpha}:t=fill:enable='between(t,{t:.4f},{t+duration_effect:.4f})'")
        elif item["action"]=="TRANSITION":
            color="white@0.9" if item.get("transition")=="WHITE_FLASH" else "black@0.75"
            filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color={color}:t=fill:enable='between(t,{max(0,t-.067):.4f},{t+.067:.4f})'")
    if debug: filters.append("drawbox=x=0:y=1010:w=iw:h=70:color=black@0.65:t=fill")
    vf="scale=1920:1080:flags=neighbor"+(","+",".join(filters) if filters else "")
    _run(["ffmpeg","-y","-i",str(base),"-i",str(track),"-vf",vf,"-map","0:v:0","-map","1:a:0","-c:v","libx264","-threads","4","-preset","veryfast","-crf","23","-c:a","aac","-b:a","192k","-t",f"{duration:.4f}","-movflags","+faststart",str(target)])


def write_clicktrack(track:Path,timeline:list[dict],target:Path,sr=48000)->None:
    y,_=librosa.load(track,sr=sr,mono=True); out=y*.48
    for item in timeline:
        if item["action"] not in {"CUT","TRANSITION","EFFECT_ONLY"}: continue
        freq,dur,gain={"CUT":(1900,.065,.52),"TRANSITION":(260,.15,.48),"EFFECT_ONLY":(1200,.025,.13)}[item["action"]]
        start=int(item["time"]*sr); n=min(int(dur*sr),len(out)-start)
        if n>0: out[start:start+n]+=gain*np.sin(2*np.pi*freq*np.arange(n)/sr)*np.hanning(n)
    target.parent.mkdir(parents=True,exist_ok=True); sf.write(target,np.clip(out,-1,1),sr)


def metrics(timeline:list[dict],logs:list[dict],duration:float,sections:list[dict])->dict:
    actions=Counter(x["action"] for x in timeline); cuts=[0.0]+[x["time"] for x in timeline if x["action"] in {"CUT","TRANSITION"}]+[duration]; shots=np.diff(sorted(set(cuts)))
    cut_logs=[x for x in logs if x["decision"] in {"CUT","TRANSITION"}]
    signal_counts=[max(1,x["supporting_stem_count"]) for x in cut_logs]
    support=Counter("3+" if n>=3 else str(n) for n in signal_counts)
    reasons=Counter(r for x in cut_logs for r in x["reason"]); effects=Counter(x.get("effect") for x in timeline if x["action"]=="EFFECT_ONLY")
    intro=sections[0]; intro_times=[0.0]+[x["time"] for x in timeline if x["action"] in {"CUT","TRANSITION"} and x["time"]<intro["end"]]+[intro["end"]]
    return {"actions":dict(actions),"cut_count":len(cut_logs),"shot_min":round(float(shots.min()),3),"shot_median":round(float(np.median(shots)),3),"shot_max":round(float(shots.max()),3),
            "intro_shot_durations":[round(x,3) for x in np.diff(intro_times)],"cut_support":{"1_signal":support["1"],"2_signals":support["2"],"3plus_signals":support["3+"]},
            "cut_reasons":dict(reasons),"effect_reasons":dict(effects),"effect_rate_per_min":round(actions["EFFECT_ONLY"]/(duration/60),3)}


def execute(output=Path("Result"),track:Path|None=None)->dict[str,Any]:
    track=track or next(Path("music").glob("*.mp3")); music=output/"music"; config=load_config()
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8")); duration=analysis["duration"]
    events=json.loads((music/"musical_event_graph.json").read_text(encoding="utf-8"))["events"]
    sections=json.loads((music/"section_pacing_plan_v3.json").read_text(encoding="utf-8"))["sections"]
    grid=json.loads((music/"metrical_grid_v3.json").read_text(encoding="utf-8")); phrases=json.loads((music/"vocal_phrases_v1.json").read_text(encoding="utf-8"))["phrases"]
    other_path=music/"stems"/"other.wav"
    if other_path.exists():
        other,sr=librosa.load(other_path,sr=22050,mono=True); novelty=librosa.onset.onset_strength(y=other,sr=sr); times=librosa.frames_to_time(np.arange(len(novelty)),sr=sr)
        chosen=[]
        for index in np.argsort(novelty)[::-1]:
            time=float(times[index])
            if all(abs(time-x)>2.0 for x in chosen):
                chosen.append(time); strength=float(novelty[index]/max(float(novelty.max()),1e-9))
                events.append({"event_id":f"other_texture_{len(chosen):03}","time":time,"salience":strength,"evidence":[{"source":"other","type":"TEXTURE_CHANGE","time":time,"strength":strength}]})
            if len(chosen)>=20: break
    bass_path=music/"stems"/"bass.wav"
    if bass_path.exists():
        bass,sr=librosa.load(bass_path,sr=22050,mono=True); envelope=librosa.feature.rms(y=bass,hop_length=512)[0]
        smooth=np.convolve(envelope,np.ones(9)/9,mode="same"); delta=np.diff(smooth,prepend=smooth[0]); times=librosa.frames_to_time(np.arange(len(delta)),sr=sr)
        chosen=[]
        for index in np.argsort(delta)[::-1]:
            time=float(times[index])
            if delta[index]<=0 or any(abs(time-x)<1.2 for x in chosen): continue
            chosen.append(time); strength=float(delta[index]/max(float(delta.max()),1e-9))
            events.append({"event_id":f"bass_entry_{len(chosen):03}","time":time,"salience":strength,"evidence":[{"source":"bass","type":"BASS_ENTRY","time":time,"strength":strength}]})
            if len(chosen)>=20: break
    candidates=fuse_candidate_moments(events,sections,grid,config); timeline,logs=run_state_machine(candidates,phrases,config,duration)
    atomic_json(music/"edit_candidates_v1.json",{"candidates":candidates}); atomic_json(music/"edit_decision_log_v1.json",{"decisions":logs}); atomic_json(music/"editorial_action_timeline_v1.json",timeline)
    report_metrics=metrics(timeline,logs,duration,sections); reports=output/"reports"; reports.mkdir(parents=True,exist_ok=True)
    lines=[]
    for x in sorted(logs,key=lambda v:max(v["utilities"].values()),reverse=True)[:50]:
        e=x["evidence"]; lines += [f"TIME: {x['time']:.3f}",f"SECTION: {x['context']['section']}",f"SHOT AGE: {x['state']['current_shot_age']:.3f}",
            f"VOCAL: {e.get('vocal_phrase_end')}",f"DRUM: impact={e.get('drum_impact')} fill={e.get('drum_fill_end')}",f"BASS: {e.get('bass_entry')}",f"OTHER: {e.get('texture_change')}",
            f"STRUCTURE: {e.get('section_boundary')}",f"UTILITIES: {x['utilities']}",f"DECISION: {x['decision']}",f"REASON: {x['reason']}",""]
    (reports/"edit_decision_fusion_report.txt").write_text("\n".join(lines),encoding="utf-8"); (reports/"edit_decision_metrics.txt").write_text(json.dumps(report_metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    preview=output/"previs"/"music_decision_fusion_v5_clean.mp4"; render_simple_previs(track,timeline,duration,preview)
    click=music/"debug"/"edit_decision_clicktrack_v1.wav"; write_clicktrack(track,timeline,click)
    return {"candidates":candidates,"timeline":timeline,"logs":logs,"metrics":report_metrics,"preview":preview,"click":click}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--output",default="Result"); p.add_argument("--music"); a=p.parse_args(argv)
    r=execute(Path(a.output),Path(a.music) if a.music else None); print(json.dumps(r["metrics"],ensure_ascii=False)); return 0


if __name__=="__main__": raise SystemExit(main())
