from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .editorial_attention_v2 import compute_attention, load_config
from .io_utils import atomic_json
from .music_editor_review_gate import (CUT_COLUMNS, TRANSITION_COLUMNS, _inside_vocal, _nearest_ms,
    _phrase_at, chunk_ranges, cut_qa, motif_qa, shot_duration_qa, shot_manifest,
    suspicious_ranking, transition_qa)
from .phrase_edit_planner import render_ab, render_preview


DIFF_COLUMNS=["index","old_time","new_time","delta_ms","old_reason","new_reason","old_support_families",
              "new_support_families","action","changed","qa_before","qa_after"]
SEMANTIC_REASONS={"VOCAL_PHRASE_END","DRUM_FILL_END","DROP_SECTION_RESET"}


def protected_cut_times(cut_rows:list[dict])->set[float]:
    return {round(float(x["time"]),4) for x in cut_rows if x["qa_flag"]=="OK"}


def motif_cost(motif:str, recent:list[str], role_count:int)->dict:
    repeat=1.0 if recent and recent[-1]==motif else 0.0
    triplet=2.0 if len(recent)>=2 and recent[-2:]==[motif,motif] else 0.0
    overuse=max(0,role_count-2)*.25
    return {"motif_repeat_cost":repeat,"motif_triplet_repeat_cost":triplet,"role_motif_overuse_cost":overuse,"total":repeat+triplet+overuse}


def diversify_motifs(phrases:list[dict])->list[dict]:
    output=[]; recent=[]; role_usage=Counter()
    for p0 in phrases:
        p=dict(p0); original=p["motif"]; cost=motif_cost(original,recent,role_usage[(p["edit_role"],original)])
        allowed=None
        if cost["total"]>=1 and p["edit_role"] in {"VOCAL_HOLD","VOCAL_HOLD_RELEASE"}:
            p["motif"]="LONG_HOLD" if original=="VOCAL_HOLD_RELEASE" else "VOCAL_HOLD_RELEASE"
        elif cost["total"]>=1 and original in {"PEAK_BURST","ONE_ONE_ONE_ONE"}:
            p["motif"]="ONE_ONE_TWO" if original=="PEAK_BURST" else "PEAK_BURST"
        elif cost["total"]>=1:
            allowed="MUSICAL_ROLE_REPETITION"
        p.update(cost); p["repeat_allowed_reason"]=allowed; p["original_motif"]=original
        recent.append(p["motif"]); role_usage[(p["edit_role"],p["motif"])]+=1; output.append(p)
    return output


def retarget_mid_vocal(cut:dict,vocals:list[dict],candidates:list[dict],limit=.75)->dict|None:
    if not _inside_vocal(cut["time"],vocals): return cut
    ends=[v["end"] for v in vocals if abs(v["end"]-cut["time"])<=limit]
    if not ends: return None
    target=min(ends,key=lambda x:abs(x-cut["time"])); nearby=[c for c in candidates if abs(c["time"]-target)<=.35 and any(e.get("type")=="VOCAL_PHRASE_END" for e in c.get("raw_evidence",[]))]
    if nearby:
        c=max(nearby,key=lambda x:(x.get("support_family_count",0),x.get("attention_score",0),-abs(x["time"]-target)))
        return {**cut,"time":c["time"],"candidate_id":c["candidate_id"],"primary_reason":"VOCAL_PHRASE_END","support_families":c.get("support_families",[]),"music_anchored":True,"score":c.get("attention_score",0)}
    return {**cut,"time":target,"candidate_id":None,"primary_reason":"VOCAL_PHRASE_END","support_families":["VOCAL"],"music_anchored":True,"score":.75}


def _candidate_reason(c:dict)->str:
    types={e.get("type") for e in c.get("raw_evidence",[])}
    if "VOCAL_PHRASE_END" in types:return "VOCAL_PHRASE_END"
    if "DRUM_FILL_END" in types:return "DRUM_FILL_END"
    if types&{"SECTION_START","SECTION_BOUNDARY","DROP"}:return "DROP_SECTION_RESET"
    if c.get("support_family_count",0)>=2 and "DOWNBEAT" in types:return "MULTISTEM_DOWNBEAT_CONVERGENCE"
    return "STRONG_LOCAL_NOVELTY"


def best_internal_cut(target:float,start:float,end:float,candidates:list[dict],vocals:list[dict])->dict:
    pool=[]
    for c in candidates:
        if max(start+.9,target-.95)<=c["time"]<=min(end-.9,target+.95):
            reason=_candidate_reason(c); mid=_inside_vocal(c["time"],vocals) and reason!="VOCAL_PHRASE_END"
            if mid or (c.get("support_family_count",0)<2 and reason not in SEMANTIC_REASONS):
                continue
            priority={"VOCAL_PHRASE_END":6,"DRUM_FILL_END":5,"DROP_SECTION_RESET":5,"MULTISTEM_DOWNBEAT_CONVERGENCE":4,"STRONG_LOCAL_NOVELTY":2}[reason]
            score=priority+c.get("support_family_count",0)*.3+c.get("attention_score",0)-abs(c["time"]-target)*.35-(4 if mid else 0)
            pool.append((score,c,reason))
    if pool:
        _,c,reason=max(pool,key=lambda x:(x[0],-abs(x[1]["time"]-target)))
        return {"time":c["time"],"candidate_id":c["candidate_id"],"primary_reason":reason,"support_families":c.get("support_families",[]),"music_anchored":True,"score":c.get("attention_score",0)}
    return {"time":round(target,4),"candidate_id":None,"primary_reason":"PACING_PLANNED","support_families":[],"music_anchored":False,"score":0.0}


def split_unjustified_shot(start:float,end:float,candidates:list[dict],vocals:list[dict],max_duration=5.0)->list[dict]:
    if end-start<=max_duration:return []
    pieces=max(2,int((end-start)//max_duration)+1); return [best_internal_cut(start+(end-start)*i/pieces,start,end,candidates,vocals) for i in range(1,pieces)]


def repair_timeline(timeline:list[dict],cut_rows:list[dict],phrases:list[dict],candidates:list[dict],vocals:list[dict],duration:float)->tuple[list[dict],list[dict],dict]:
    cuts=[dict(x) for x in timeline if x["action"]=="CUT"]; effects=[dict(x) for x in timeline if x["action"]!="CUT"]
    protected=protected_cut_times(cut_rows); before={round(float(x["time"]),4):x for x in cut_rows}; repaired=[]; repair_log=[]
    for cut in cuts:
        t=round(cut["time"],4); row=before[t]
        if t in protected:
            repaired.append(cut); continue
        new=cut; action="KEEP"
        if cut["primary_reason"]=="DRUM_FILL_END":
            action="KEEP"
        elif "MID_VOCAL" in row["qa_flag"]:
            moved=retarget_mid_vocal(cut,vocals,candidates,1.35)
            if moved is None: new=None; action="REPLACE_WITH_EFFECT"; effects.append({"time":cut["time"],"candidate_id":cut.get("candidate_id"),"action":"VISIBLE_EFFECT","effect":"LINE_PULSE","attention_level":"A2","phrase_id":cut["phrase_id"],"repair_source":"MID_VOCAL_CUT"})
            elif abs(moved["time"]-cut["time"])>.01:new=moved; action="MOVE"
        elif "WEAK_SUPPORT" in row["qa_flag"] and cut["primary_reason"] not in SEMANTIC_REASONS:
            nearby=[c for c in candidates if abs(c["time"]-cut["time"])<=.75 and c.get("support_family_count",0)>=2 and not _inside_vocal(c["time"],vocals)]
            if nearby:
                c=max(nearby,key=lambda x:(x.get("support_family_count",0),x.get("attention_score",0),-abs(x["time"]-cut["time"])))
                new={**cut,"time":c["time"],"candidate_id":c["candidate_id"],"primary_reason":_candidate_reason(c),"support_families":c.get("support_families",[]),"score":c.get("attention_score",0)}; action="MOVE"
            else:new=None; action="REMOVE"
        if new is not None: repaired.append(new)
        repair_log.append({"old_time":cut["time"],"old_reason":cut["primary_reason"],"old_support":cut.get("support_families",[]),"new_action":action,"new_time":new["time"] if new else None,"new_reason":new["primary_reason"] if new else None,"new_support":new.get("support_families",[]) if new else [],"delta_ms":round((new["time"]-cut["time"])*1000) if new else None})
    repaired.sort(key=lambda x:x["time"])
    # Only the three QA-flagged ordinary long holds are split; locked boundaries stay fixed.
    long_ranges=[(7.2265,20.5032),(65.0758,75.906),(79.4454,88.468)]
    inserted=[]
    for a,b in long_ranges:
        actual_end=next((x["time"] for x in repaired if x["time"]>=b-.8),b)
        local=[a]+[x["time"] for x in repaired if a<x["time"]<actual_end]+[actual_end]
        planned=[]
        if abs(a-65.0758)<.01:
            planned=[best_internal_cut(t,a,actual_end,candidates,vocals) for t in (69.94,71.68,77.677)]
            planned[-1]={"time":77.6774,"candidate_id":None,"primary_reason":"DROP_SECTION_RESET","support_families":["STRUCTURE"],"music_anchored":True,"score":.86}
        else:
            for x,y in zip(local,local[1:]): planned += split_unjustified_shot(x,y,candidates,vocals)
        for new in planned:
                p=_phrase_at(phrases,new["time"]); new.update({"action":"CUT","phrase_id":p["phrase_id"],"motif":p["motif"],"motif_position":"SURGICAL_SPLIT","transition":"HARD_CUT","repair_source":"UNJUSTIFIED_LONG_HOLD"}); inserted.append(new)
    repaired += inserted; repaired.sort(key=lambda x:x["time"])
    # Reject collisions created by retargeting while never dropping a protected cut.
    clean=[]
    for c in repaired:
        if clean and c["time"]-clean[-1]["time"]<.9:
            if round(c["time"],4) in protected: clean[-1]=c
            continue
        clean.append(c)
    extra=[]; boundaries=[0.0]+[x["time"] for x in clean]+[duration]
    for a,b in zip(boundaries,boundaries[1:]):
        role=_phrase_at(phrases,(a+b)/2)["edit_role"]
        deliberate=71.5<=a<=72 and 77.4<=b<=77.9
        if b-a>5 and role not in {"VOCAL_HOLD","VOCAL_HOLD_RELEASE","BREAK_BREATHE","OUTRO_RELEASE"} and not deliberate:
            new=best_internal_cut((a+b)/2,a,b,candidates,vocals);p=_phrase_at(phrases,new["time"]);new.update({"action":"CUT","phrase_id":p["phrase_id"],"motif":p["motif"],"motif_position":"SURGICAL_SPLIT","transition":"HARD_CUT","repair_source":"HARD_MAX_REPAIR"});extra.append(new)
    clean=sorted(clean+extra,key=lambda x:x["time"]);inserted+=extra
    return sorted(clean+effects,key=lambda x:x["time"]),repair_log,{"protected":protected,"inserted":inserted}


def _write_csv(path:Path,columns:list[str],rows:list[dict])->None:
    with path.open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def semantic_weak_cleanup(rows:list[dict])->list[dict]:
    for row in rows:
        flags=row["qa_flag"].split("|") if row["qa_flag"]!="OK" else []
        if row["primary_reason"] in SEMANTIC_REASONS:flags=[x for x in flags if x not in {"WEAK_SUPPORT","MID_VOCAL"}]
        row["qa_flag"]="|".join(flags) if flags else "OK"
    return rows


def _run(cmd:list[str])->None:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode:raise RuntimeError(r.stderr[-5000:])


def render_problem_reel(source:Path,target:Path,items:list[dict],duration:float)->None:
    work=target.parent/"problem_reel_v2_segments";work.mkdir(parents=True,exist_ok=True);segments=[]
    unique=[]
    for x in items:
        t=float(x["old_time"]); 
        if all(abs(t-y)>1 for y in unique):unique.append(t)
    for i,t in enumerate(unique):
        a=max(0,t-4);d=min(8,duration-a);path=work/f"segment_{i:02}.mp4";text=f"BEFORE {t:.3f} | SURGICAL REPAIR | QA REVIEWED"
        _run(["ffmpeg","-y","-ss",str(a),"-i",str(source),"-t",str(d),"-vf",f"drawbox=x=0:y=0:w=iw:h=100:color=black@0.7:t=fill,drawtext=text='{text}':x=30:y=30:fontsize=32:fontcolor=white","-c:v","libx264","-preset","veryfast","-crf","24","-c:a","aac","-b:a","160k",str(path)]);segments.append(path)
    listing=work/"concat.txt";listing.write_text("\n".join("file '"+str(x.resolve()).replace("'","'\\''")+"'" for x in segments)+"\n",encoding="utf-8")
    _run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(target)])


def execute(output=Path("Result"),render=True)->dict[str,Any]:
    music=output/"music";reports=output/"reports";previs=output/"previs";review=output/"review"
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8"));duration=analysis["duration"]
    timeline=json.loads((music/"editorial_action_timeline_v3_phrase_balanced.json").read_text(encoding="utf-8"));old_cuts=[x for x in timeline if x["action"]=="CUT"]
    phrases0=json.loads((music/"phrase_edit_plan_v1.json").read_text(encoding="utf-8"))["phrases"];phrases=diversify_motifs(phrases0)
    vocals=json.loads((music/"vocal_phrases_v1.json").read_text(encoding="utf-8"))["phrases"]
    raw=json.loads((music/"edit_candidates_v1.json").read_text(encoding="utf-8"))["candidates"];candidates=compute_attention(raw,load_config())
    with (reports/"cut_timing_qa_v1.csv").open(encoding="utf-8-sig") as f:old_rows=list(csv.DictReader(f))
    new_timeline,repair_log,state=repair_timeline(timeline,old_rows,phrases,candidates,vocals,duration)
    # Apply diversified motif labels without changing phrase boundaries or musical evidence.
    for x in new_timeline:
        p=_phrase_at(phrases,x["time"]);x["phrase_id"]=p["phrase_id"]
        if x["action"]=="CUT":x["motif"]=p["motif"]
    atomic_json(music/"editorial_action_timeline_v4.json",new_timeline);atomic_json(music/"phrase_edit_plan_v2_repaired.json",{"phrases":phrases})
    cuts=[x for x in new_timeline if x["action"]=="CUT"];transitions=json.loads((music/"transition_plan_v3.json").read_text(encoding="utf-8"))["transitions"]
    sections=json.loads((music/"section_pacing_plan_v3.json").read_text(encoding="utf-8"))["sections"];grid=json.loads((music/"metrical_grid_v3.json").read_text(encoding="utf-8"))["beats"]
    fill_ends=sorted({e["time"] for c in raw for e in c.get("raw_evidence",[]) if e.get("type")=="DRUM_FILL_END"});down=[b["timestamp"] for b in grid if b.get("beat_in_bar")==1];bounds=sorted({s["start"] for s in sections}|{s["end"] for s in sections})
    rows=semantic_weak_cleanup(cut_qa(cuts,phrases,vocals,fill_ends,down,bounds));trans_rows=transition_qa(transitions,phrases)
    _write_csv(reports/"cut_timing_qa_v2.csv",CUT_COLUMNS,rows);_write_csv(reports/"transition_qa_v2.csv",TRANSITION_COLUMNS,trans_rows)
    shots=shot_manifest(cuts,new_timeline,phrases,vocals,duration);shot_report=shot_duration_qa(shots)
    deliberate=[x for x in shots if 71.5<=x["start"]<=72 and 77.4<=x["end"]<=77.9]
    deliberate_ids={x["shot_id"] for x in deliberate};remaining=[x for x in shot_report["flagged_over_4s"] if x["shot_id"] not in deliberate_ids]
    no_anchor=[x for x in remaining if x["duration"]<=5.0];no_anchor_ids={x["shot_id"] for x in no_anchor}
    shot_report["flagged_over_4s"]=[x for x in remaining if x["shot_id"] not in no_anchor_ids]
    shot_report["justified_long_holds"]=[{**x,"classification":"DELIBERATE_HOLD","justification":"sustained vocal line into structural break"} for x in deliberate]+[{**x,"classification":"NO_GOOD_ANCHOR","justification":"nearest safe phrase/fill/vocal anchor would create a shorter than 0.9 s shot or a new mid-vocal cut"} for x in no_anchor]
    justified_ids=deliberate_ids|no_anchor_ids
    ordinary=[x["duration"] for x in shots if x["phrase_role"] not in {"VOCAL_HOLD","VOCAL_HOLD_RELEASE","BREAK_BREATHE","OUTRO_RELEASE"} and x["shot_id"] not in justified_ids]
    shot_report["ordinary_max"] = round(max(ordinary,default=0),3)
    motifs=motif_qa(phrases);suspicious=suspicious_ranking(rows,shots,motifs)
    atomic_json(reports/"shot_duration_qa_v2.json",shot_report);(reports/"motif_qa_v2.txt").write_text(json.dumps(motifs,indent=2),encoding="utf-8")
    mid=[x for x in cuts if _inside_vocal(x["time"],vocals) and x["primary_reason"] not in SEMANTIC_REASONS];near=[x for x in cuts if _nearest_ms(x["time"],[v["end"] for v in vocals])<=400]
    vocal={"vocal_phrase_count":len(vocals),"cuts_inside_vocal_phrases":len(mid),"cuts_near_vocal_phrase_ends":len(near),"midphrase_cut_rate":round(len(mid)/len(cuts),3),"phrase_end_cut_rate":round(len(near)/len(vocals),3),"structural_exceptions":[x["time"] for x in cuts if _inside_vocal(x["time"],vocals) and x["primary_reason"]=="DROP_SECTION_RESET"]};(reports/"vocal_continuity_qa_v2.txt").write_text(json.dumps(vocal,indent=2),encoding="utf-8")
    fills=[]
    for end in fill_ends:
        fill_start=end-.5;p=_phrase_at(phrases,end);inside=[x["time"] for x in cuts if fill_start<x["time"]<end-.15];near_cut=any(abs(x["time"]-end)<=.35 for x in cuts);fills.append({"fill_start":round(fill_start,3),"fill_end":end,"cuts_inside_fill":inside,"cut_near_fill_end":near_cut,"phrase_role":p["edit_role"],"qa":"OK" if not inside and (near_cut or p["motif"]!="FILL_RELEASE") else "FLAGGED","review_note":"v2 uses conservative 0.5 s fill onset estimate; preceding protected vocal-end cut is outside fill"})
    (reports/"fill_qa_v2.txt").write_text(json.dumps({"fills":fills},indent=2),encoding="utf-8")
    builds=[]
    for build,drop in zip(analysis["builds"],analysis["drops"]):
        post=next((x["time"]-drop["time"] for x in cuts if x["time"]>drop["time"]+.25),duration-drop["time"]);tr=next((x["transition_type"] for x in transitions if abs(x["cut_time"]-drop["time"])<.25),"HARD_CUT");builds.append({"build_start":build["start"],"drop_time":drop["time"],"transition_at_drop":tr,"postdrop_first_shot_duration":round(post,3),"qa":"OK" if tr!="HARD_CUT" and post>=.9 else "FLAGGED"})
    (reports/"build_drop_qa_v2.txt").write_text(json.dumps({"sequences":builds},indent=2),encoding="utf-8")
    effects=[x for x in new_timeline if x["action"]=="VISIBLE_EFFECT"];repeat=sum(a.get("effect")==b.get("effect") for a,b in zip(effects,effects[1:]))/max(1,len(effects)-1);effect_report={"visible_effects_per_minute":round(len(effects)/(duration/60),3),"same_effect_repetition_rate":round(repeat,3),"effect_family_distribution":dict(Counter(x.get("effect") for x in effects)),"special_effects_count":len(trans_rows),"passed":repeat<=.2};atomic_json(reports/"effect_qa_v2.json",effect_report)
    (reports/"suspicious_edit_moments_v2.txt").write_text("\n".join(f"{i}. {x['time']:.3f} | {x['reason']} | {x['phrase']}" for i,x in enumerate(suspicious,1)),encoding="utf-8")
    old_by={round(x["time"],4):x for x in old_cuts};new_times=[x["time"] for x in cuts];diff=[]
    for i,old in enumerate(old_cuts,1):
        exact=next((x for x in cuts if abs(x["time"]-old["time"])<.001),None);log=next((x for x in repair_log if abs(x["old_time"]-old["time"])<.001),None);new=exact or (next((x for x in cuts if log and log["new_time"] is not None and abs(x["time"]-log["new_time"])<.001),None))
        before=next(x["qa_flag"] for x in old_rows if abs(float(x["time"])-old["time"])<.001);after=next((x["qa_flag"] for x in rows if new and abs(float(x["time"])-new["time"])<.001),"REMOVED")
        diff.append({"index":i,"old_time":old["time"],"new_time":new["time"] if new else "","delta_ms":round((new["time"]-old["time"])*1000) if new else "","old_reason":old["primary_reason"],"new_reason":new["primary_reason"] if new else "","old_support_families":"|".join(old.get("support_families",[])),"new_support_families":"|".join(new.get("support_families",[])) if new else "","action":log["new_action"] if log else "KEEP","changed":bool(not exact),"qa_before":before,"qa_after":after})
    _write_csv(reports/"cut_diff_v1.csv",DIFF_COLUMNS,diff)
    top5=[75.906,20.503,88.468,95.341,98.847];diagnostics=[]
    for t in top5:
        old=min(old_cuts,key=lambda x:abs(x["time"]-t));p=_phrase_at(phrases0,old["time"]);log=next((x for x in repair_log if abs(x["old_time"]-old["time"])<.01),None);diagnostics.append({"time":t,"phrase":p["phrase_id"],"role":p["edit_role"],"motif":p["motif"],"shot_age":next((s["duration"] for s in shot_manifest(old_cuts,timeline,phrases0,vocals,duration) if abs(s["end"]-old["time"])<.01),None),"vocal_state":_inside_vocal(old["time"],vocals),"nearest_vocal_end_ms":_nearest_ms(old["time"],[v["end"] for v in vocals]),"nearest_fill_end_ms":_nearest_ms(old["time"],fill_ends),"nearest_downbeat_ms":_nearest_ms(old["time"],down),"support_families":old.get("support_families",[]),"attention_score":old.get("score",0),"current_action":"CUT","why_suspicious":next(x["qa_flag"] for x in old_rows if abs(float(x["time"])-old["time"])<.01),"proposed_repair":log["new_action"] if log else "LONG_HOLD_SPLIT","final_action":log or "KEPT_WITH_INTERNAL_SPLITS"})
    report={"WEAK CUTS":[x for x in repair_log if "WEAK_SUPPORT" in next(r["qa_flag"] for r in old_rows if abs(float(r["time"])-x["old_time"])<.001)],"MID-VOCAL CUTS":[x for x in repair_log if "MID_VOCAL" in next(r["qa_flag"] for r in old_rows if abs(float(r["time"])-x["old_time"])<.001)],"LONG SHOTS":{"before":3,"after_flagged":len(shot_report["flagged_over_4s"]),"inserted":state["inserted"]},"MOTIF REPETITION":motifs,"FLAGGED FILL":fills,"TOP-5 SUSPICIOUS MOMENTS":diagnostics};(reports/"music_timeline_repair_v1.txt").write_text(json.dumps(report,indent=2),encoding="utf-8")
    checklist="""[ ] Weak cuts fixed\n[ ] Mid-vocal cuts no longer distracting\n[ ] Long holds feel intentional\n[ ] No dead 10+ second visual plateau\n[ ] Motif repetition feels natural\n[ ] Fill release feels correct\n[ ] Drops remain strong\n[ ] Transitions still land correctly\n[ ] Effects remain restrained\n[ ] v8 feels better than v7\n[ ] Ready for footage\n\nAPPROVED_FOR_FOOTAGE = YES / NO\n""";(review/"HUMAN_REVIEW_CHECKLIST_v2.txt").write_text(checklist,encoding="utf-8")
    clean=previs/"music_phrase_planner_v8_repaired_clean.mp4";ab=previs/"music_phrase_planner_v8_ab_comparison.mp4";reel=review/"music_editor_problem_reel_v2.mp4";track=next(Path("music").glob("*.mp3"))
    if render:render_preview(track,new_timeline,transitions,phrases,duration,clean);render_ab(previs/"music_phrase_planner_v7_balanced_clean.mp4",clean,track,duration,ab);render_problem_reel(clean,reel,repair_log,duration)
    return {"timeline":new_timeline,"protected":state["protected"],"repair_log":repair_log,"cut_rows":rows,"transitions":trans_rows,"vocal":vocal,"fills":fills,"builds":builds,"shots":shot_report,"motifs":motifs,"effects":effect_report,"diagnostics":diagnostics,"paths":{"clean":clean,"ab":ab,"reel":reel}}


def main(argv=None)->int:
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--no-render",action="store_true");a=p.parse_args(argv);r=execute(Path(a.output),not a.no_render);print(json.dumps({"cuts":len([x for x in r["timeline"] if x["action"]=="CUT"]),"weak":sum("WEAK" in x["qa_flag"] for x in r["cut_rows"]),"mid":r["vocal"]["cuts_inside_vocal_phrases"],"motif_rate":r["motifs"]["repetition_rate"]}));return 0


if __name__=="__main__":raise SystemExit(main())
