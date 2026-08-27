from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from .editorial_attention_v2 import compute_attention, load_config, spam_metrics
from .io_utils import atomic_json


ROLES = {
    "INTRO_BUILD", "VOCAL_HOLD", "VOCAL_HOLD_RELEASE", "GROOVE_STEADY",
    "GROOVE_SYNCOPATED", "BUILD_ACCELERATE", "PREDROP_HOLD", "DROP_RESET",
    "PEAK_DRIVE", "PEAK_BURST", "BREAK_BREATHE", "RELEASE", "OUTRO_RELEASE",
}
MOTIFS: dict[str, tuple[float, ...]] = {
    "LONG_HOLD": (4,), "TWO_TWO": (2, 2), "TWO_ONE_ONE": (2, 1, 1),
    "ONE_ONE_TWO": (1, 1, 2), "ONE_ONE_ONE_ONE": (1, 1, 1, 1),
    "BUILD": (2, 1, .5, .5), "PREDROP": (3, 1), "DROP_RESET": (1, 2),
    "VOCAL_HOLD_RELEASE": (4,), "FILL_RELEASE": (4,),
    "PEAK_BURST": (1, 1, .5, .5, 1), "BREAK": (4,),
}
REASON_PRIORITY = ("DROP_SECTION_RESET", "VOCAL_PHRASE_END", "DRUM_FILL_END",
                   "PHRASE_BOUNDARY", "MULTISTEM_DOWNBEAT_CONVERGENCE",
                   "STRONG_LOCAL_NOVELTY", "PACING_PLANNED")
EFFECTS = ("BRIGHTNESS_PULSE", "SCALE_PULSE", "ZOOM_PULSE", "LINE_PULSE")


def _overlap(a: float, b: float, c: float, d: float) -> float:
    return max(0.0, min(b, d) - max(a, c))


def assign_role(phrase: dict, previous: dict | None = None, next_role: str | None = None) -> str:
    """Deterministic functional role; no verse/chorus labels are required."""
    base = str(phrase.get("section_role", phrase.get("functional_role", "GROOVE"))).upper()
    vocal, drums = phrase.get("vocal_density", 0), phrase.get("drum_density", 0)
    slope, energy = phrase.get("energy_slope", 0), phrase.get("energy", 0)
    drop_distance = phrase.get("drop_proximity", 99)
    if base == "OUTRO": return "OUTRO_RELEASE"
    if base == "BREAK": return "BREAK_BREATHE"
    if base == "RELEASE": return "RELEASE"
    if phrase.get("drop_at_start"): return "DROP_RESET"
    if drop_distance <= phrase.get("duration", 0) + .25 and slope > .05: return "PREDROP_HOLD"
    if base == "INTRO" or (slope > .16 and energy < .72): return "INTRO_BUILD" if base == "INTRO" else "BUILD_ACCELERATE"
    if base == "PEAK": return "PEAK_BURST" if drums > 2.6 or phrase.get("novelty", 0) > .68 else "PEAK_DRIVE"
    if vocal >= .42: return "VOCAL_HOLD_RELEASE" if phrase.get("vocal_end_near_end") else "VOCAL_HOLD"
    return "GROOVE_SYNCOPATED" if drums > 3.7 else "GROOVE_STEADY"


def select_motif(phrase: dict, previous_motif: str | None = None, next_role: str | None = None) -> tuple[str, float]:
    role = phrase.get("edit_role") or assign_role(phrase, next_role=next_role)
    preferred = {
        "INTRO_BUILD": "TWO_TWO", "VOCAL_HOLD": "LONG_HOLD",
        "VOCAL_HOLD_RELEASE": "VOCAL_HOLD_RELEASE", "GROOVE_STEADY": "TWO_TWO",
        "GROOVE_SYNCOPATED": "TWO_ONE_ONE", "BUILD_ACCELERATE": "BUILD",
        "PREDROP_HOLD": "PREDROP", "DROP_RESET": "DROP_RESET",
        "PEAK_DRIVE": "ONE_ONE_TWO", "PEAK_BURST": "PEAK_BURST",
        "BREAK_BREATHE": "BREAK", "RELEASE": "LONG_HOLD", "OUTRO_RELEASE": "BREAK",
    }[role]
    alternatives = {
        "TWO_TWO": "ONE_ONE_TWO", "LONG_HOLD": "TWO_TWO", "ONE_ONE_TWO": "TWO_ONE_ONE",
        "TWO_ONE_ONE": "ONE_ONE_TWO", "PEAK_BURST": "ONE_ONE_ONE_ONE",
    }
    penalty = 0.0
    if preferred == previous_motif and preferred in alternatives:
        penalty = .35
        preferred = alternatives[preferred]
    return preferred, penalty


def motif_windows(phrase: dict) -> list[dict]:
    """Expand a flexible motif into windows, never into fabricated evidence."""
    motif, start, end = phrase["motif"], phrase["start"], phrase["end"]
    duration = end - start
    bar = duration / max(float(phrase.get("bars", 4)), 1)
    units = MOTIFS[motif]
    positions = np.cumsum(units)[:-1].tolist()
    if motif in {"VOCAL_HOLD_RELEASE", "FILL_RELEASE"}: positions = [max(0.0, phrase.get("bars", 4) - .12)]
    if motif == "DROP_RESET": positions = [] if phrase.get("drop_at_start") else [0]
    windows = []
    for i, pos in enumerate(positions):
        center = min(end - .05, start + pos * bar)
        if motif == "VOCAL_HOLD_RELEASE" and phrase.get("preferred_vocal_end"):
            center = phrase["preferred_vocal_end"]
        if motif == "FILL_RELEASE" and phrase.get("preferred_fill_end"):
            center = phrase["preferred_fill_end"]
        windows.append({"window_id": f"{phrase['phrase_id']}_w{i+1:02}", "center": round(center, 4),
                        "start": round(max(start, center - .3), 4), "end": round(min(end, center + .3), 4),
                        "motif_position_bars": pos, "tolerance_ms": 300})
    if phrase.get("drop_at_start"):
        windows.insert(0, {"window_id": f"{phrase['phrase_id']}_drop", "center": start,
                           "start": max(0, start-.12), "end": min(end, start+.12),
                           "motif_position_bars": 0, "tolerance_ms": 120})
    return windows


def _reason(candidate: dict, phrase: dict) -> str:
    types = {x.get("type") for x in candidate.get("raw_evidence", [])}
    if types & {"DROP", "SECTION_START", "SECTION_BOUNDARY"}: return "DROP_SECTION_RESET"
    if "VOCAL_PHRASE_END" in types: return "VOCAL_PHRASE_END"
    if "DRUM_FILL_END" in types: return "DRUM_FILL_END"
    if candidate.get("support_family_count", 0) >= 2 and "DOWNBEAT" in types: return "MULTISTEM_DOWNBEAT_CONVERGENCE"
    if candidate.get("local_novelty", {}).get("local_percentile", 0) >= .82: return "STRONG_LOCAL_NOVELTY"
    return "PHRASE_BOUNDARY"


def choose_candidate(window: dict, candidates: list[dict], phrase: dict, last_cut: float = -99) -> dict:
    pool = [c for c in candidates if window["start"] <= c["time"] <= window["end"]]
    scored = []
    vocal_heavy = phrase["edit_role"] in {"VOCAL_HOLD", "VOCAL_HOLD_RELEASE"}
    for c in pool:
        types = {x.get("type") for x in c.get("raw_evidence", [])}
        if vocal_heavy and c["time"] < phrase["end"]-.45 and "VOCAL_PHRASE_END" not in types:
            continue
        support = c.get("support_family_count", 0)
        score = (1.15*c.get("attention_score", 0) + .22*support
                 + 1.5*("VOCAL_PHRASE_END" in types) + 1.3*("DRUM_FILL_END" in types)
                 + .3*("DOWNBEAT" in types) + 1.6*bool(types & {"DROP", "SECTION_START", "SECTION_BOUNDARY"})
                 + .2*c.get("local_novelty", {}).get("local_percentile", 0)
                 - .8*abs(c["time"]-window["center"])/max(.3, window["end"]-window["start"])
                 - .32*(support <= 1) - .9*(c["time"]-last_cut < .9))
        scored.append((score, c))
    if not scored or max(scored, key=lambda x: x[0])[0] < .05:
        return {"time": window["center"], "candidate_id": None, "primary_reason": "PACING_PLANNED",
                "support_families": [], "music_anchored": False, "score": 0.0}
    score, candidate = max(scored, key=lambda x: (x[0], x[1].get("attention_score", 0), -abs(x[1]["time"]-window["center"])))
    return {"time": candidate["time"], "candidate_id": candidate["candidate_id"],
            "primary_reason": _reason(candidate, phrase), "support_families": candidate.get("support_families", []),
            "music_anchored": True, "score": round(float(score), 4)}


def choose_effect(candidate: dict, memory: list[str]) -> tuple[str | None, float]:
    types = {x.get("type") for x in candidate.get("raw_evidence", [])}
    order = (["BRIGHTNESS_PULSE", "LINE_PULSE"] if types & {"SNARE_LIKE", "IMPACT"}
             else ["SCALE_PULSE", "ZOOM_PULSE"] if "KICK_LIKE" in types
             else ["ZOOM_PULSE", "LINE_PULSE"] if "BASS_ENTRY" in types else list(EFFECTS))
    for effect in order + list(EFFECTS):
        if not memory or effect != memory[-1]:
            penalty = .4 * memory[-3:].count(effect)
            if penalty < .8: return effect, penalty
    return None, 1.0


def plan_transition(from_role: str, to_role: str, boundary: float, energy_delta: float,
                    support_families: list[str], special_count: int) -> dict:
    pair = (from_role, to_role)
    kind = "HARD_CUT"
    if special_count < 8:
        if to_role == "DROP_RESET" or ("BUILD" in from_role and "PEAK" in to_role): kind = "WHITE_FLASH" if special_count % 2 == 0 else "ZOOM_THROUGH"
        elif "PEAK" in from_role and to_role == "BREAK_BREATHE": kind = "DIP_TO_BLACK" if energy_delta < 0 else "BLUR_CUT"
        elif from_role == "BREAK_BREATHE" and to_role in {"RELEASE", "OUTRO_RELEASE"}: kind = "CROSSFADE"
        elif "PEAK" in from_role and to_role in {"RELEASE", "OUTRO_RELEASE"}: kind = "CROSSFADE"
        elif from_role == "INTRO_BUILD" and to_role.startswith("GROOVE") and energy_delta > .25: kind = "ZOOM_THROUGH"
        elif abs(energy_delta) > .32: kind = "BLUR_CUT"
    duration = {"WHITE_FLASH":.14, "DIP_TO_BLACK":.36, "CROSSFADE":.4, "ZOOM_THROUGH":.24, "BLUR_CUT":.24, "WHIP":.18, "HARD_CUT":0}[kind]
    return {"boundary_time": round(boundary,4), "from_role": from_role, "to_role": to_role,
            "energy_delta": round(energy_delta,4), "support_families": support_families,
            "transition_type": kind, "start_time": round(boundary-duration/2,4), "peak_time": round(boundary,4),
            "cut_time": round(boundary,4), "end_time": round(boundary+duration/2,4),
            "reason": f"PHRASE_ROLE_CHANGE:{from_role}->{to_role}",
            "confidence": round(min(.98,.62+abs(energy_delta)*.3),3), "boundary_treatment": True}


def build_phrases(sections: list[dict], beats: list[float], vocal_phrases: list[dict],
                  analysis: dict, candidates: list[dict]) -> list[dict]:
    beats = [float(x.get("timestamp", x.get("time", 0))) if isinstance(x, dict) else float(x) for x in beats]
    period = float(np.median(np.diff(beats))) if len(beats)>2 else 60/analysis["tempo"]["selected"]
    bar = period*4; drops = [x["time"] for x in analysis.get("drops", [])]
    result=[]
    for section in sections:
        bounds=[section["start"]]
        cursor=section["start"]
        while cursor+4*bar < section["end"]-.7:
            cursor += 4*bar; bounds.append(cursor)
        bounds.append(section["end"])
        for a,b in zip(bounds,bounds[1:]):
            vocal_overlap=sum(_overlap(a,b,v["start"],v["end"]) for v in vocal_phrases)/(b-a)
            local=[c for c in candidates if a<=c["time"]<b]
            fill_ends=[c["time"] for c in local if any(e.get("type")=="DRUM_FILL_END" for e in c.get("raw_evidence",[]))]
            drum=sum(any(e.get("source")=="drums" for e in c.get("raw_evidence",[])) for c in local)/(b-a)
            energies=[max((e.get("strength",0) for e in c.get("raw_evidence",[])),default=0) for c in local]
            nearest_drop=min((d-a for d in drops if d>=a),default=99)
            local_vocal_ends=[v["end"] for v in vocal_phrases if a+.3<v["end"]<=b+.15]
            vocal_end=bool(local_vocal_ends)
            p={"phrase_id":f"phrase_{len(result)+1:03}","start":round(a,4),"end":round(b,4),"duration":round(b-a,4),
               "bars":round((b-a)/bar,2),"section":section["section_id"],"functional_role":section["functional_role"],
               "section_role":section["functional_role"],"vocal_density":round(vocal_overlap,4),"drum_density":round(drum,4),
               "bass_energy":round(sum(any(e.get("source")=="bass" for e in c.get("raw_evidence",[])) for c in local)/max(1,len(local)),4),
               "energy":round(float(np.mean(energies)) if energies else section["energy"],4),
               "energy_slope":round((energies[-1]-energies[0]) if len(energies)>1 else 0,4),
               "novelty":round(max((c.get("local_novelty",{}).get("local_percentile",0) for c in local),default=0),4),
               "drop_proximity":round(nearest_drop,4),"drop_at_start":any(abs(d-a)<.2 for d in drops),"vocal_end_near_end":vocal_end,
               "preferred_vocal_end":round(local_vocal_ends[-1],4) if local_vocal_ends else None,
               "preferred_fill_end":round(fill_ends[-1],4) if fill_ends else None}
            result.append(p)
    previous=None
    for i,p in enumerate(result):
        p["edit_role"]=assign_role(p, result[i-1] if i else None)
        p["motif"],p["motif_repetition_penalty"]=select_motif(p,previous)
        if p.get("preferred_fill_end") and p["edit_role"] not in {"VOCAL_HOLD","VOCAL_HOLD_RELEASE","PREDROP_HOLD","DROP_RESET"}:
            p["motif"]="FILL_RELEASE"
        previous=p["motif"]
        p["desired_cut_windows"]=motif_windows(p)
        p["effect_budget"]={"VOCAL_HOLD":1,"VOCAL_HOLD_RELEASE":1,"BREAK_BREATHE":0,"PREDROP_HOLD":1,"BUILD_ACCELERATE":3,"PEAK_BURST":3,"PEAK_DRIVE":2}.get(p["edit_role"],2)
        p["transition_intent"]="STRUCTURAL_RESET" if p["edit_role"]=="DROP_RESET" else "ROLE_BOUNDARY"
    return result


def build_timeline(phrases: list[dict], candidates: list[dict], duration: float) -> tuple[list[dict],list[dict]]:
    cuts=[]; last=-99
    for phrase in phrases:
        for window in phrase["desired_cut_windows"]:
            pick=choose_candidate(window,candidates,phrase,last)
            if pick["time"]-last < .9: continue
            cuts.append({**pick,"action":"CUT","phrase_id":phrase["phrase_id"],"motif":phrase["motif"],
                         "motif_position":window["motif_position_bars"],"desired_window":window})
            last=pick["time"]
    # Intro readability is explicit and phrase-driven.
    for t in (2.4,4.8):
        if all(abs(t-x["time"])>.5 for x in cuts): cuts.append({"time":t,"candidate_id":None,"primary_reason":"PACING_PLANNED","support_families":[],"music_anchored":False,"score":0,"action":"CUT","phrase_id":phrases[0]["phrase_id"],"motif":phrases[0]["motif"],"motif_position":round(t/(phrases[0]["duration"]/max(phrases[0]["bars"],1)),2),"desired_window":{"center":t,"start":t-.3,"end":t+.3}})
    cuts.sort(key=lambda x:x["time"])
    transitions=[]; special=0
    for a,b in zip(phrases,phrases[1:]):
        support=next((x.get("support_families",[]) for x in cuts if abs(x["time"]-b["start"])<.35),[])
        tr=plan_transition(a["edit_role"],b["edit_role"],b["start"],b["energy"]-a["energy"],support,special)
        if tr["transition_type"]!="HARD_CUT": special+=1
        transitions.append(tr)
    for cut in cuts:
        tr=min(transitions,key=lambda x:abs(x["cut_time"]-cut["time"]),default=None)
        cut["transition"] = tr["transition_type"] if tr and abs(tr["cut_time"]-cut["time"])<.35 else "HARD_CUT"
    effect_memory=[]; timeline=list(cuts)
    for p in phrases:
        eligible=[c for c in candidates if p["start"]<=c["time"]<p["end"] and c["attention_level"] in {"A1","A2","A3","A4"} and all(abs(c["time"]-x["time"])>.25 for x in cuts)]
        for c in sorted(eligible,key=lambda x:x["attention_score"],reverse=True)[:p["effect_budget"]+1]:
            effect,penalty=choose_effect(c,effect_memory)
            if effect:
                timeline.append({"time":c["time"],"candidate_id":c["candidate_id"],"action":"VISIBLE_EFFECT","effect":effect,"effect_repetition_penalty":penalty,"attention_level":c["attention_level"],"phrase_id":p["phrase_id"]}); effect_memory.append(effect)
    return sorted(timeline,key=lambda x:x["time"]),transitions


def _run(cmd:list[str])->None:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode: raise RuntimeError(r.stderr[-5000:])


def transition_filter(transition: dict) -> str | None:
    t=transition["cut_time"]; kind=transition["transition_type"]; a=transition["start_time"]; b=transition["end_time"]
    if kind=="HARD_CUT": return None
    if kind=="WHITE_FLASH": return f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.92:t=fill:enable='between(t,{a},{b})'"
    if kind=="DIP_TO_BLACK": return f"drawbox=x=0:y=0:w=iw:h=ih:color=black@0.9:t=fill:enable='between(t,{a},{b})'"
    if kind=="CROSSFADE": return f"tmix=frames=9:weights='1 1 1 1 1 1 1 1 1':enable='between(t,{a},{b})'"
    if kind=="ZOOM_THROUGH": return f"scale=w='iw*(1+0.12*between(t,{a},{b}))':h='ih*(1+0.12*between(t,{a},{b}))':eval=frame,crop=1920:1080"
    if kind=="BLUR_CUT": return f"boxblur=8:2:enable='between(t,{a},{b})'"
    if kind=="WHIP": return f"crop=w=iw:h=ih:x='120*sin((t-{a})/{max(b-a,.01)}*PI)':y=0:enable='between(t,{a},{b})'"
    return None


def render_preview(track:Path,timeline:list[dict],transitions:list[dict],phrases:list[dict],duration:float,target:Path,debug=False)->None:
    cuts=sorted({0.0,duration,*[x["time"] for x in timeline if x["action"]=="CUT"]})
    colors=["0x13213c","0xd9485f","0x155276","0x208a7b","0xdf8c4b","0x654385","0x0068a5","0xb92727"]
    filters=[f"drawbox=x=0:y=0:w=iw:h=ih:color={colors[i%len(colors)]}:t=fill:enable='between(t,{a:.4f},{b:.4f})'" for i,(a,b) in enumerate(zip(cuts,cuts[1:]))]
    for tr in transitions:
        f=transition_filter(tr)
        if f: filters.append(f)
    for x in timeline:
        if x["action"]=="VISIBLE_EFFECT": filters.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.16:t=fill:enable='between(t,{x['time']:.4f},{x['time']+.07:.4f})'")
    if debug:
        filters.append("drawbox=x=0:y=0:w=iw:h=150:color=black@0.65:t=fill")
        for p in phrases:
            text=f"{p['section']} | {p['phrase_id']} | {p['edit_role']} | {p['motif']} | FX {p['effect_budget']}"
            safe=text.replace("'","\\'").replace(":","\\:")
            filters.append(f"drawtext=text='{safe}':x=35:y=35:fontsize=31:fontcolor=white:enable='between(t,{p['start']},{p['end']})'")
    chain="[0:v]"+",".join(filters)+"[out]"
    target.parent.mkdir(parents=True,exist_ok=True)
    _run(["ffmpeg","-y","-f","lavfi","-i",f"color=c=black:s=1920x1080:r=30:d={duration:.4f}","-i",str(track),"-filter_complex",chain,"-map","[out]","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-r","30","-s","1920x1080","-c:a","aac","-b:a","192k","-t",f"{duration:.4f}","-movflags","+faststart",str(target)])


def render_ab(left:Path,right:Path,track:Path,duration:float,target:Path)->None:
    _run(["ffmpeg","-y","-i",str(left),"-i",str(right),"-i",str(track),"-filter_complex","[0:v]scale=960:1080[l];[1:v]scale=960:1080[r];[l][r]hstack=inputs=2[v]","-map","[v]","-map","2:a:0","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","192k","-t",f"{duration:.4f}","-movflags","+faststart",str(target)])


def write_clicktrack(track:Path,phrases:list[dict],timeline:list[dict],transitions:list[dict],target:Path,sr=48000)->dict:
    y,_=librosa.load(track,sr=sr,mono=True); out=y*.12; peaks=[]
    events=[]
    events += [(p["start"],180,.12,.72) for p in phrases]
    events += [(w["center"],900,.035,.48) for p in phrases for w in p["desired_cut_windows"]]
    events += [(x["time"],2100,.07,.95) for x in timeline if x["action"]=="CUT"]
    for tr in transitions:
        if tr["transition_type"]!="HARD_CUT": events += [(tr["cut_time"]-.06,300,.05,.7),(tr["cut_time"]+.03,420,.05,.7)]
    for t,freq,dur,gain in events:
        start=int(t*sr); n=min(int(dur*sr),len(out)-start)
        if n<=0: continue
        tone=gain*np.sin(2*np.pi*freq*np.arange(n)/sr)*np.hanning(n); out[start:start+n]+=tone
        bg=np.sqrt(np.mean((y[start:start+n]*.12)**2))+1e-9; peaks.append(20*np.log10((np.sqrt(np.mean(tone**2))+1e-9)/bg))
    target.parent.mkdir(parents=True,exist_ok=True); sf.write(target,np.clip(out,-1,1),sr)
    return {"markers":len(events),"minimum_snr_db":round(float(min(peaks)),3),"passed":bool(min(peaks)>=6)}


def metrics(phrases:list[dict],timeline:list[dict],transitions:list[dict],duration:float,vocals:list[dict]) -> dict:
    cuts=[x for x in timeline if x["action"]=="CUT"]; effects=[x for x in timeline if x["action"]=="VISIBLE_EFFECT"]
    repeats=sum(a.get("effect")==b.get("effect") for a,b in zip(effects,effects[1:]))/max(1,len(effects)-1)
    mid=sum(any(v["start"]+.25<x["time"]<v["end"]-.35 for v in vocals) for x in cuts)
    ends=sum(any(abs(x["time"]-v["end"])<=.4 for v in vocals) for x in cuts)
    fill_ends=sum(x["primary_reason"]=="DRUM_FILL_END" for x in cuts)
    special=[x for x in transitions if x["transition_type"]!="HARD_CUT"]
    motif_counts=Counter(p["motif"] for p in phrases)
    return {"phrase_count":len(phrases),"role_distribution":dict(Counter(p["edit_role"] for p in phrases)),"motif_usage":dict(motif_counts),
            "motif_repetition_rate":round(sum(a["motif"]==b["motif"] for a,b in zip(phrases,phrases[1:]))/max(1,len(phrases)-1),3),
            "cuts_per_phrase":round(len(cuts)/len(phrases),3),"cut_count":len(cuts),"vocal_midphrase_cut_rate":round(mid/max(1,len(cuts)),3),
            "vocal_phrase_end_cut_rate":round(ends/max(1,len(vocals)),3),"fill_end_cut_rate":round(fill_ends/max(1,len(cuts)),3),
            "predrop_hold_duration":round(max((p["duration"] for p in phrases if p["edit_role"]=="PREDROP_HOLD"),default=0),3),
            "post_drop_first_shot_duration":round(min((b["time"]-a["time"] for a,b in zip(cuts,cuts[1:]) if a["primary_reason"]=="DROP_SECTION_RESET"),default=0),3),
            "visible_effects_per_minute":round(len(effects)/(duration/60),3),"same_effect_repetition":round(repeats,3),
            "special_transition_count":len(special),"pacing_planned_cuts":sum(not x["music_anchored"] for x in cuts)}


def execute(output=Path("Result"),track:Path|None=None,render=True)->dict[str,Any]:
    track=track or next(Path("music").glob("*.mp3")); music=output/"music"; reports=output/"reports"; previs=output/"previs"
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8")); duration=analysis["duration"]
    sections=json.loads((music/"section_pacing_plan_v3.json").read_text(encoding="utf-8"))["sections"]
    grid=json.loads((music/"metrical_grid_v3.json").read_text(encoding="utf-8")); vocals=json.loads((music/"vocal_phrases_v1.json").read_text(encoding="utf-8"))["phrases"]
    raw=json.loads((music/"edit_candidates_v1.json").read_text(encoding="utf-8"))["candidates"]
    candidates=compute_attention(raw,load_config()); phrases=build_phrases(sections,grid["beats"],vocals,analysis,candidates)
    timeline,transitions=build_timeline(phrases,candidates,duration); report=metrics(phrases,timeline,transitions,duration,vocals)
    atomic_json(music/"phrase_edit_plan_v1.json",{"schema_version":"1.0","hierarchy":"TRACK>SECTIONS>PHRASES>MOTIF>WINDOWS>FUSED_TIMING","phrases":phrases})
    atomic_json(music/"transition_plan_v3.json",{"schema_version":"3.0","transitions":transitions})
    atomic_json(music/"editorial_action_timeline_v3_phrase_balanced.json",timeline); atomic_json(reports/"phrase_rhythm_metrics.json",report)
    reports.mkdir(parents=True,exist_ok=True); (reports/"phrase_edit_plan_report.txt").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    cuts=[x for x in timeline if x["action"]=="CUT"]; times=[0]+[x["time"] for x in cuts]+[duration]; lines=[]
    for i,x in enumerate(cuts): lines.append(f"{x['time']:.3f} | {x['phrase_id']} | {x['motif']}@{x['motif_position']} | {x['primary_reason']} | {','.join(x['support_families']) or '-'} | {'music-anchored' if x['music_anchored'] else 'pacing-planned'} | {x['transition']} | before={x['time']-times[i]:.3f} | after={times[i+2]-x['time']:.3f}")
    (reports/"final_cut_list_v7.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    audibility=write_clicktrack(track,phrases,timeline,transitions,music/"debug"/"phrase_planner_clicktrack_v1.wav"); report["clicktrack_audibility"]=audibility; atomic_json(reports/"phrase_rhythm_metrics.json",report)
    clean=previs/"music_phrase_planner_v7_balanced_clean.mp4"; debug=previs/"music_phrase_planner_v7_debug.mp4"; ab=previs/"music_phrase_planner_v7_ab_comparison.mp4"
    if render:
        render_preview(track,timeline,transitions,phrases,duration,clean); render_preview(track,timeline,transitions,phrases,duration,debug,True)
        render_ab(previs/"music_attention_balanced_v6_clean.mp4",clean,track,duration,ab)
    return {"phrases":phrases,"timeline":timeline,"transitions":transitions,"metrics":report,"paths":{"clean":clean,"debug":debug,"ab":ab}}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--output",default="Result"); p.add_argument("--music"); p.add_argument("--no-render",action="store_true"); a=p.parse_args(argv)
    result=execute(Path(a.output),Path(a.music) if a.music else None,not a.no_render); print(json.dumps(result["metrics"],ensure_ascii=False)); return 0


if __name__=="__main__": raise SystemExit(main())
