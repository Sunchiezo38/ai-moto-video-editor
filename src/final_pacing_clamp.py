from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .editorial_attention_v2 import compute_attention, load_config
from .io_utils import atomic_json
from .music_editor_review_gate import _phrase_at
from .phrase_edit_planner import render_ab, render_preview


ROLE_MAX={"INTRO_BUILD":3.0,"BUILD_ACCELERATE":3.0,"PEAK_DRIVE":3.5,"PEAK_BURST":3.5,
          "BREAK_BREATHE":4.5,"RELEASE":4.5,"OUTRO_RELEASE":4.5}


def refresh_deadline(role:str,cyclic:bool=True)->float:
    if role=="INTRO_BUILD":return 3.0
    if role in {"BUILD_ACCELERATE","PEAK_DRIVE","PEAK_BURST"}:return 3.5
    if role in {"BREAK_BREATHE","RELEASE","OUTRO_RELEASE"}:return 4.5
    return 3.6 if cyclic else 4.2


def _reason(candidate:dict)->str:
    types={x.get("type") for x in candidate.get("raw_evidence",[])}
    if "VOCAL_PHRASE_END" in types:return "VOCAL_PHRASE_END"
    if types&{"SECTION_START","SECTION_BOUNDARY"}:return "PHRASE_BOUNDARY"
    if "DRUM_FILL_END" in types:return "DRUM_FILL_END"
    if candidate.get("support_family_count",0)>=2 and "DOWNBEAT" in types:return "MULTISTEM_DOWNBEAT_CONVERGENCE"
    if candidate.get("local_novelty",{}).get("local_percentile",0)>=.8:return "LOCAL_NOVELTY"
    return "PACING_REFRESH"


def choose_refresh(target:float,left:float,right:float,candidates:list[dict])->dict:
    pool=[]
    priority={"VOCAL_PHRASE_END":6,"PHRASE_BOUNDARY":5,"DRUM_FILL_END":4,"MULTISTEM_DOWNBEAT_CONVERGENCE":3,"LOCAL_NOVELTY":2,"PACING_REFRESH":0}
    for c in candidates:
        if max(left+.75,target-.65)<=c["time"]<=min(right-.75,target+.65):
            reason=_reason(c);score=priority[reason]+c.get("support_family_count",0)*.25+c.get("attention_score",0)-abs(c["time"]-target)
            if reason!="PACING_REFRESH":pool.append((score,c,reason))
    if pool:
        _,c,reason=max(pool,key=lambda x:(x[0],-abs(x[1]["time"]-target)))
        return {"time":c["time"],"candidate_id":c["candidate_id"],"primary_reason":reason,"support_families":c.get("support_families",[]),"music_anchored":True,"score":c.get("attention_score",0)}
    return {"time":round(target,4),"candidate_id":None,"primary_reason":"PACING_REFRESH","support_families":[],"music_anchored":False,"score":0.0}


def clamp_timeline(timeline:list[dict],phrases:list[dict],candidates:list[dict],duration:float)->tuple[list[dict],list[dict]]:
    cuts=sorted((dict(x) for x in timeline if x["action"]=="CUT"),key=lambda x:x["time"]);other=[dict(x) for x in timeline if x["action"]!="CUT"]
    boundaries=[0.0]+[x["time"] for x in cuts]+[duration];inserted=[];report=[]
    for left,right in zip(boundaries,boundaries[1:]):
        p=_phrase_at(phrases,(left+right)/2);limit=min(4.5,refresh_deadline(p["edit_role"],True));old=right-left
        if old<=limit+.001:continue
        pieces=math.ceil(old/limit);new=[]
        for i in range(1,pieces):
            pick=choose_refresh(left+old*i/pieces,left,right,candidates);p2=_phrase_at(phrases,pick["time"])
            pick.update({"action":"CUT","phrase_id":p2["phrase_id"],"motif":p2["motif"],"motif_position":"VISUAL_REFRESH_DEADLINE","transition":"HARD_CUT","refresh_policy":"CYCLIC_GROOVE_1_TO_2_BARS"});inserted.append(pick);new.append(pick)
        times=[left]+[x["time"] for x in new]+[right]
        report.append({"old_start":left,"old_end":right,"old_duration":round(old,4),"new_split_times":[x["time"] for x in new],"new_durations":[round(b-a,4) for a,b in zip(times,times[1:])],"reason":"VISUAL_REFRESH_DEADLINE","music_support":[x["primary_reason"] for x in new],"pacing_refresh_used":any(x["primary_reason"]=="PACING_REFRESH" for x in new)})
    final_cuts=sorted(cuts+inserted,key=lambda x:x["time"]);return sorted(final_cuts+other,key=lambda x:x["time"]),report


def shot_metrics(timeline:list[dict],duration:float)->dict:
    cuts=[x["time"] for x in timeline if x["action"]=="CUT"];values=[b-a for a,b in zip([0.]+cuts,cuts+[duration])]
    return {"cut_count":len(cuts),"shot_count":len(values),"min":round(min(values),3),"median":round(sorted(values)[len(values)//2],3),"max":round(max(values),3),"shots_over_4_5":sum(x>4.5+.001 for x in values),"shots_over_5":sum(x>5+.001 for x in values),"microshots_under_0_75":sum(x<.75-.001 for x in values),"pacing_refresh_cuts":sum(x.get("primary_reason")=="PACING_REFRESH" for x in timeline)}


def execute(output=Path("Result"),render=True)->dict[str,Any]:
    music=output/"music";timeline=json.loads((music/"editorial_action_timeline_v4.json").read_text(encoding="utf-8"));phrases=json.loads((music/"phrase_edit_plan_v2_repaired.json").read_text(encoding="utf-8"))["phrases"]
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8"));duration=analysis["duration"];raw=json.loads((music/"edit_candidates_v1.json").read_text(encoding="utf-8"))["candidates"];candidates=compute_attention(raw,load_config())
    final,repairs=clamp_timeline(timeline,phrases,candidates,duration);metrics=shot_metrics(final,duration)
    atomic_json(music/"editorial_action_timeline_v5.json",final);atomic_json(music/"music_timeline_v5_lock.json",{"status":"MUSIC_TIMELINE_PROVISIONAL_LOCKED","timeline":"editorial_action_timeline_v5.json","metrics":metrics})
    reports=output/"reports";reports.mkdir(parents=True,exist_ok=True);(reports/"visual_refresh_repair_v1.txt").write_text(json.dumps({"status":"MUSIC_TIMELINE_PROVISIONAL_LOCKED","repairs":repairs,"metrics":metrics},indent=2),encoding="utf-8")
    clean=output/"previs"/"music_phrase_planner_v9_refresh_clamped_clean.mp4";ab=output/"previs"/"music_phrase_planner_v9_ab_comparison.mp4"
    if render:
        track=next(Path("music").glob("*.mp3"));transitions=json.loads((music/"transition_plan_v3.json").read_text(encoding="utf-8"))["transitions"]
        render_preview(track,final,transitions,phrases,duration,clean);render_ab(output/"previs"/"music_phrase_planner_v8_repaired_clean.mp4",clean,track,duration,ab)
    return {"timeline":final,"repairs":repairs,"metrics":metrics,"paths":{"clean":clean,"ab":ab}}


def main(argv=None)->int:
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--no-render",action="store_true");a=p.parse_args(argv);r=execute(Path(a.output),not a.no_render);print(json.dumps(r["metrics"]));return 0


if __name__=="__main__":raise SystemExit(main())
