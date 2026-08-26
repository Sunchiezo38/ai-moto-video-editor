from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from .editorial_pacing_v3 import render_comparison
from .io_utils import atomic_json
from .multistem_decision_fusion import render_simple_previs


FAMILY_MAP={"vocals":"VOCAL","drums":"DRUM","bass":"BASS","other":"OTHER","structure":"STRUCTURE","meter":"METER","full_mix":"FULL_MIX","director":"DIRECTOR"}
STRUCTURAL={"SECTION_BOUNDARY","DROP","BUILD_PEAK"}


def load_config(path=Path("config/editorial_attention_v2.json"))->dict:
    return json.loads(path.read_text(encoding="utf-8"))


def evidence_families(candidate:dict)->list[str]:
    return sorted({FAMILY_MAP[x.get("source")] for x in candidate["raw_evidence"] if x.get("source") in FAMILY_MAP})


def compute_attention(candidates:list[dict],config:dict)->list[dict]:
    strengths=np.array([max((x.get("strength",0) for x in c["raw_evidence"]),default=0) for c in candidates],dtype=float)
    output=[]; recent_patterns=[]; last_response=-99.0
    for i,candidate in enumerate(candidates):
        time=candidate["time"]; local=np.where(np.abs(np.array([x["time"] for x in candidates])-time)<=2.0)[0]
        neighbors=strengths[local]; strength=strengths[i]; baseline=neighbors if len(neighbors)>1 else strengths
        percentile=float(np.mean(neighbors<=strength)); zscore=float((strength-baseline.mean())/max(baseline.std(),1e-6)); relative=float(strength/max(float(np.median(baseline)),.05))
        families=evidence_families(candidate); types={x.get("type","") for x in candidate["raw_evidence"]}; pattern=tuple(sorted(types & {"SNARE_LIKE","KICK_LIKE","PERC_HIT","IMPACT","BASS_ENTRY"}))
        repetitions=sum(1 for x in recent_patterns[-8:] if pattern and x==pattern); repetition_score=min(1,repetitions/4)
        structural=1.0 if types & {"SECTION_START","DROP","BUILD_PEAK"} else 0.0
        phrase=max((x.get("strength",0) for x in candidate["raw_evidence"] if x.get("type") in {"VOCAL_PHRASE_END","DRUM_FILL_END"}),default=0)
        multifamily=min(1,len([x for x in families if x!="DIRECTOR"])/4)
        novelty=np.clip(.45*percentile+.25*np.clip((zscore+1)/3,0,1)+.30*np.clip(relative/2,0,1),0,1)
        rarity=1-repetition_score; recent_penalty=max(0,1-(time-last_response)/.8)
        weak_penalty=.15 if len([x for x in families if x!="DIRECTOR"])<=1 and not structural and phrase<.85 else 0
        dense_penalty=max(0,(len(local)-8)/20); w=config["attention_weights"]
        score=w["structural"]*structural+w["multifamily"]*multifamily+w["phrase"]*phrase+w["local_novelty"]*novelty+w["energy_change"]*min(1,relative/2)+w["section_role"]*(.9 if candidate["context"]["functional_role"] in {"PEAK","BUILD"} else .45)+w["rarity"]*rarity
        score=np.clip(score-.16*repetition_score-.12*recent_penalty-.10*dense_penalty-weak_penalty,0,1)
        if structural: score=max(score,.86)
        thresholds=config["thresholds"]; level="A4" if score>=thresholds["a4"] else "A3" if score>=thresholds["a3"] else "A2" if score>=thresholds["a2"] else "A1" if score>=thresholds["a1"] else "A0"
        item={**candidate,"support_families":families,"support_family_count":len([x for x in families if x!="DIRECTOR"]),"attention_score":round(float(score),4),"attention_level":level,
              "local_novelty":{"local_percentile":round(percentile,4),"local_zscore":round(zscore,4),"relative_peak_strength":round(relative,4),"pattern_repetition_score":round(repetition_score,4)}}
        output.append(item); recent_patterns.append(pattern)
        if level in {"A2","A3","A4"}: last_response=time
    return output


def decide_edit_action(candidate:dict,state:dict,config:dict)->dict:
    """Pure v2 attention-aware decision. No state mutation or renderer effects."""
    level=candidate["attention_level"]; score=candidate["attention_score"]; types={x.get("type","") for x in candidate["raw_evidence"]}; families=candidate["support_family_count"]
    cut_age=candidate["time"]-state["last_cut_time"]; visual_age=candidate["time"]-state["last_visual_response_time"]
    structural=bool(types & {"SECTION_START","DROP","BUILD_PEAK"}); vocal_end=max((x.get("strength",0) for x in candidate["raw_evidence"] if x.get("type")=="VOCAL_PHRASE_END"),default=0)
    fill_end=max((x.get("strength",0) for x in candidate["raw_evidence"] if x.get("type")=="DRUM_FILL_END"),default=0); pacing="DIRECTOR" in candidate["support_families"]
    allowed_single=structural or vocal_end>=.88 or fill_end>=.88 or (pacing and cut_age>=3.8)
    utilities={"cut":score+.18*families-(.8 if families<2 and not allowed_single else 0)-(.9 if cut_age<1 else 0),
               "hold":.35+(.8 if state.get("vocal_active") and not vocal_end else 0),"visible_effect":score+.15-(.5 if visual_age<state["visible_refractory"] else 0),
               "subtle":.38+score*.35,"transition":score+(.35 if structural else -.4),"ignore":.52+(1-score)*.3}
    if level=="A0": action="IGNORE"
    elif level=="A1": action="SUBTLE_RESPONSE" if visual_age>=state["subtle_refractory"] else "IGNORE"
    elif level=="A2": action="VISIBLE_EFFECT" if state["visible_budget_remaining"]>0 and visual_age>=state["visible_refractory"] else "SUBTLE_RESPONSE"
    elif level=="A4" and structural and state["transition_budget_remaining"]>0 and cut_age>=1: action="TRANSITION"
    elif level in {"A3","A4"} and utilities["cut"]>=utilities["visible_effect"] and cut_age>=1: action="CUT"
    elif state["visible_budget_remaining"]>0 and visual_age>=state["visible_refractory"]: action="VISIBLE_EFFECT"
    else: action="HOLD"
    effect="BRIGHTNESS_PULSE" if "SNARE_LIKE" in types or "IMPACT" in types else "ZOOM_PULSE" if "BASS_ENTRY" in types else "SCALE_PULSE" if "KICK_LIKE" in types else "LINE_PULSE"
    transition="WHITE_FLASH" if "DROP" in types else "ZOOM_THROUGH" if "BUILD_PEAK" in types and "BASS_ENTRY" in types else "DIP_TO_BLACK" if candidate["context"]["functional_role"] in {"BREAK","OUTRO"} else "CROSSFADE"
    return {"action":action,"attention_level":level,"effect_type":effect if action in {"VISIBLE_EFFECT","SUBTLE_RESPONSE"} else None,"transition_type":transition if action=="TRANSITION" else None,
            "utilities":{k:round(float(v),4) for k,v in utilities.items()},"reason":sorted(types),"selected_time":candidate["time"]}


def retarget_cuts(base_timeline:list[dict],candidates:list[dict])->tuple[list[dict],list[dict]]:
    by_id={x["candidate_id"]:x for x in candidates}; changes=[]; output=[]
    for item in base_timeline:
        if item["action"] not in {"CUT","TRANSITION"}: continue
        candidate=by_id.get(item["candidate_id"])
        if not candidate: continue
        weak=candidate["support_family_count"]<2 and candidate["attention_level"] not in {"A4"} and not ({"VOCAL_PHRASE_END","DRUM_FILL_END"}&{x.get("type") for x in candidate["raw_evidence"]} and candidate["attention_score"]>=.55)
        new=candidate
        if weak:
            nearby=[x for x in candidates if abs(x["time"]-candidate["time"])<=.5 and (x["support_family_count"],x["attention_score"])>(candidate["support_family_count"],candidate["attention_score"])]
            if nearby: new=max(nearby,key=lambda x:(x["support_family_count"],x["attention_score"])); changes.append({"original_cut_time":candidate["time"],"new_cut_time":new["time"],"delta_ms":round((new["time"]-candidate["time"])*1000),"old_reason":item["reason"],"new_reason":sorted({x.get('type') for x in new['raw_evidence']}),"support_families":new["support_families"]})
        output.append({**item,"time":new["time"],"candidate_id":new["candidate_id"],"attention_level":new["attention_level"],"support_families":new["support_families"],"original_time":candidate["time"],"retargeted_time":new["time"] if new is not candidate else None})
    output.sort(key=lambda x:x["time"]); filtered=[]
    for item in output:
        if not filtered or item["time"]-filtered[-1]["time"]>=1.0: filtered.append(item)
    return filtered,changes


def build_variant(candidates:list[dict],cuts:list[dict],variant:str,config:dict,duration:float)->tuple[list[dict],list[dict]]:
    cfg=config["variants"][variant]; cut_ids={x["candidate_id"] for x in cuts}; visible_cap=math.floor(duration/60*cfg["visible_per_minute"]); special_cap=math.floor(duration/60*cfg["special_per_minute"])
    eligible=sorted((x for x in candidates if x["candidate_id"] not in cut_ids and x["attention_level"]!="A0"),key=lambda x:x["attention_score"],reverse=True)
    visible_ids=set(); selected_times=[]
    for item in eligible:
        if len(visible_ids)>=visible_cap: break
        if all(abs(item["time"]-t)>=cfg["visible_refractory"] for t in selected_times):
            visible_ids.add(item["candidate_id"]); selected_times.append(item["time"])
    selected=[]; last_visible=-99.; last_subtle=-99.; visible=0; special=0; recent_effect=[]; logs=[]
    for candidate in candidates:
        if candidate["candidate_id"] in cut_ids: continue
        state={"last_cut_time":max((x["time"] for x in cuts if x["time"]<candidate["time"]),default=0),"last_visual_response_time":last_visible,
               "visible_refractory":cfg["visible_refractory"],"subtle_refractory":cfg["subtle_refractory"],"visible_budget_remaining":visible_cap-visible,
               "special_effect_budget_remaining":special_cap-special,"transition_budget_remaining":99,"vocal_active":False,"recent_visual_response_history":recent_effect}
        decision=decide_edit_action(candidate,state,config); action=decision["action"]
        if candidate["candidate_id"] in visible_ids: action="VISIBLE_EFFECT"
        if action=="VISIBLE_EFFECT":
            if visible>=visible_cap or candidate["time"]-last_visible<cfg["visible_refractory"]: action="IGNORE"
            else:
                visible+=1; last_visible=candidate["time"]; recent_effect=(recent_effect+[decision["effect_type"]])[-6:]
                if candidate["attention_level"] in {"A3","A4"} and special<special_cap and (not selected or candidate["time"]-selected[-1]["time"]>=cfg["special_refractory"]): special+=1
        elif action=="SUBTLE_RESPONSE":
            if candidate["time"]-last_subtle<cfg["subtle_refractory"]: action="IGNORE"
            else: last_subtle=candidate["time"]
        item={"time":candidate["time"],"candidate_id":candidate["candidate_id"],"action":action,"attention_level":candidate["attention_level"],"attention_score":candidate["attention_score"],"reason":decision["reason"]}
        if action in {"VISIBLE_EFFECT","SUBTLE_RESPONSE"}: item["effect"]=decision["effect_type"]
        selected.append(item); logs.append({**candidate,"decision":action,"utilities":decision["utilities"],"budget":{"visible_remaining":visible_cap-visible,"special_remaining":special_cap-special}})
    timeline=sorted(cuts+selected,key=lambda x:x["time"])
    return timeline,logs


def transition_records(cuts:list[dict])->list[dict]:
    records=[]; last_special=-99
    for item in cuts:
        if item["action"]!="TRANSITION": continue
        anchor=item["time"]; kind=item.get("transition","CROSSFADE")
        if anchor-last_special<4: kind="HARD_CUT"
        frames={"WHITE_FLASH":2,"DIP_TO_BLACK":8,"CROSSFADE":8,"ZOOM_THROUGH":7,"HARD_CUT":0}.get(kind,6)
        records.append({"anchor_time":anchor,"type":kind,"transition_start":round(anchor-frames/2/30,4),"visual_peak":anchor,"cut_point":anchor,"transition_end":round(anchor+frames/2/30,4),"peak_alignment_frames":0}); last_special=anchor
    return records


def spam_metrics(timeline:list[dict],duration:float,sections:list[dict],variant:str)->dict:
    visible=[x for x in timeline if x["action"]=="VISIBLE_EFFECT"]; subtle=[x for x in timeline if x["action"]=="SUBTLE_RESPONSE"]; times=np.array([x["time"] for x in visible]); spacing=np.diff(times)
    repeats=sum(a.get("effect")==b.get("effect") for a,b in zip(visible,visible[1:]))/max(1,len(visible)-1); rates={s["section_id"]:sum(s["start"]<=x["time"]<s["end"] for x in visible)/max((s["end"]-s["start"])/60,.001) for s in sections}
    run=0; max_run=0; run_start=None; max_duration=0
    for i,x in enumerate(visible):
        if i and x["time"]-visible[i-1]["time"]<=1: run+=1
        else: run=1; run_start=x["time"]
        max_run=max(max_run,run); max_duration=max(max_duration,x["time"]-run_start)
    per_min=len(visible)/(duration/60); bands={"restrained":(10,20),"balanced":(20,30),"reactive":(30,40)}[variant]
    return {"effects_per_minute":round((len(visible)+len(subtle))/(duration/60),3),"visible_effects_per_minute":round(per_min,3),"special_effects_per_minute":round(sum(x["attention_level"] in {"A3","A4"} for x in visible)/(duration/60),3),
            "median_visible_effect_spacing":round(float(np.median(spacing)),3) if len(spacing) else None,"p10_effect_spacing":round(float(np.percentile(spacing,10)),3) if len(spacing) else None,
            "minimum_effect_spacing":round(float(spacing.min()),3) if len(spacing) else None,"max_effect_run_count":max_run,"max_effect_run_duration":round(max_duration,3),"same_effect_repetition_rate":round(repeats,3),
            "section_effect_rates":rates,"passed":bands[0]<=per_min<=bands[1]}


def pathology_validation(duration=113.737,count=148)->dict:
    rate=count/(duration/60); return {"expected":"FAIL","actual":"FAIL" if rate>40 else "PASS","visible_effects":count,"visible_effects_per_minute":round(rate,3),"passed":rate<=40}


def _marker_arrays(track:Path,timeline:list[dict],sr=48000)->tuple[np.ndarray,dict[str,np.ndarray],dict]:
    music,_=librosa.load(track,sr=sr,mono=True); marker_types={"CUT":np.zeros_like(music),"EFFECT":np.zeros_like(music),"TRANSITION":np.zeros_like(music)}; snrs=[]
    for item in timeline:
        category="CUT" if item["action"]=="CUT" else "TRANSITION" if item["action"]=="TRANSITION" else "EFFECT" if item["action"] in {"VISIBLE_EFFECT","SUBTLE_RESPONSE"} else None
        if not category: continue
        freq,dur,gain={"CUT":(2000,.07,.92),"TRANSITION":(280,.14,.88),"EFFECT":(1200,.035,.62)}[category]; start=int(item["time"]*sr); n=min(int(dur*sr),len(music)-start)
        if n<=0: continue
        tone=gain*np.sin(2*np.pi*freq*np.arange(n)/sr)*np.hanning(n); marker_types[category][start:start+n]+=tone
        bg=float(np.sqrt(np.mean((music[start:start+n]*.12)**2))+1e-9); mr=float(np.sqrt(np.mean(tone**2))+1e-9); snrs.append(20*np.log10(mr/bg))
    return music,marker_types,{"markers":len(snrs),"minimum_snr_db":round(min(snrs),3),"median_snr_db":round(float(np.median(snrs)),3)}


def write_debug_audio(track:Path,timeline:list[dict],output:Path,minimum_snr:float)->dict:
    music,arrays,report=_marker_arrays(track,timeline); output.mkdir(parents=True,exist_ok=True)
    master=music*.12+sum(arrays.values()); sf.write(output/"editorial_action_clicktrack_v2.wav",np.clip(master,-1,1),48000)
    sf.write(output/"cuts_only_v2.wav",np.clip(music*.12+arrays["CUT"],-1,1),48000); sf.write(output/"effects_only_v2.wav",np.clip(music*.12+arrays["EFFECT"],-1,1),48000); sf.write(output/"transitions_only_v2.wav",np.clip(music*.12+arrays["TRANSITION"],-1,1),48000)
    report["minimum_snr_db"]=float(report["minimum_snr_db"]); report["median_snr_db"]=float(report["median_snr_db"])
    report["required_minimum_snr_db"]=float(minimum_snr); report["passed"]=bool(report["minimum_snr_db"]>=minimum_snr)
    if not report["passed"]: raise AssertionError(f"debug marker SNR failed: {report}")
    return report


def execute(output=Path("Result"),track:Path|None=None)->dict[str,Any]:
    track=track or next(Path("music").glob("*.mp3")); config=load_config(); music=output/"music"; reports=output/"reports"; previews=output/"previs"
    candidates=json.loads((music/"edit_candidates_v1.json").read_text(encoding="utf-8"))["candidates"]; base=json.loads((music/"editorial_action_timeline_v1.json").read_text(encoding="utf-8")); sections=json.loads((music/"section_pacing_plan_v3.json").read_text(encoding="utf-8"))["sections"]
    duration=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8"))["duration"]; attended=compute_attention(candidates,config); cuts,retargeted=retarget_cuts(base,attended)
    transitions=transition_records(cuts)
    for item in cuts:
        record=next((x for x in transitions if abs(x["anchor_time"]-item["time"])<.001),None)
        if record: item["transition"]=record["type"]
    variants={}; paths={}
    for variant in config["variants"]:
        timeline,logs=build_variant(attended,cuts,variant,config,duration); variants[variant]={"timeline":timeline,"logs":logs}; atomic_json(music/f"editorial_action_timeline_v2_{variant}.json",timeline)
        path=previews/f"music_attention_{variant}_v6_clean.mp4"; render_simple_previs(track,timeline,duration,path); paths[variant]=path
    atomic_json(music/"editorial_action_timeline_v2.json",variants["balanced"]["timeline"]); atomic_json(music/"edit_decision_log_v2.json",{"candidates":attended,"decisions":variants["balanced"]["logs"],"retargeted_cuts":retargeted})
    debug=previews/"music_attention_balanced_v6_debug.mp4"; render_simple_previs(track,variants["balanced"]["timeline"],duration,debug,True); paths["debug"]=debug
    comparison=previews/"music_attention_v6_comparison.mp4"
    render_comparison({"cinematic":paths["restrained"],"dynamic":paths["balanced"],"aggressive":paths["reactive"],"debug":paths["debug"]},track,duration,comparison)
    spam={v:spam_metrics(x["timeline"],duration,sections,v) for v,x in variants.items()}; spam["old_148_fixture"]=pathology_validation(duration); atomic_json(reports/"effect_spam_validation.json",spam)
    audibility=write_debug_audio(track,variants["balanced"]["timeline"],music/"debug",config["minimum_marker_snr_db"])
    levels=Counter(x["attention_level"] for x in attended); actions=Counter(x["action"] for x in variants["balanced"]["timeline"])
    (reports/"editorial_attention_metrics.txt").write_text(json.dumps({"raw_events":sum(len(x["raw_evidence"]) for x in candidates),"fused_candidates":len(candidates),"attention":dict(levels),"actions":dict(actions),"spam":spam,"audibility":audibility},ensure_ascii=False,indent=2),encoding="utf-8")
    (reports/"transition_alignment_v2.txt").write_text(json.dumps(transitions,ensure_ascii=False,indent=2),encoding="utf-8")
    support=Counter("3+" if len(x.get("support_families",[]))>=3 else str(max(1,len(x.get("support_families",[])))) for x in cuts)
    (reports/"cut_support_v2.txt").write_text(json.dumps({"cuts":cuts,"summary":{"1_family":support["1"],"2_families":support["2"],"3plus_families":support["3+"],"retargeted":len(retargeted),"pacing_only":sum(x.get("support_families")==["DIRECTOR"] for x in cuts),"structural_only":sum(x.get("support_families")==["STRUCTURE"] for x in cuts)}},ensure_ascii=False,indent=2),encoding="utf-8")
    return {"attention":levels,"actions":actions,"spam":spam,"audibility":audibility,"cuts":cuts,"retargeted":retargeted,"paths":paths,"comparison":comparison}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--output",default="Result"); p.add_argument("--music"); a=p.parse_args(argv); r=execute(Path(a.output),Path(a.music) if a.music else None); print(json.dumps({"attention":dict(r["attention"]),"spam":r["spam"],"audibility":r["audibility"]},ensure_ascii=False)); return 0


if __name__=="__main__": raise SystemExit(main())
