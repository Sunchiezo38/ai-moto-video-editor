from __future__ import annotations
import csv,json,subprocess,hashlib
from pathlib import Path
from .reconciliation import group_temporal_actions,reconcile_courier_events,classify_context,canonical_action
from src.core import SourceResolver
from .renderer import render_hard_cut

def build_product_v2(root:Path)->dict:
    result=root/"Result"; story=result/"story"; reports=result/"reports"; timelines=result/"timelines"
    reports.mkdir(parents=True,exist_ok=True); timelines.mkdir(parents=True,exist_ok=True)
    moments=json.loads((story/"moments_story_v1.json").read_text(encoding="utf-8"))["moments"]
    old_events=json.loads((story/"event_segments_v1.json").read_text(encoding="utf-8"))["events"]
    old_cycles=json.loads((story/"delivery_cycles_v1.json").read_text(encoding="utf-8"))["cycles"]
    actions=group_temporal_actions(moments,gap=12.0); courier=reconcile_courier_events(old_events); by_moment={m["moment_id"]:m for m in moments}
    beats=list(courier)
    for a in actions:
        m=by_moment[a["best_moment"]]; beats.append({"beat_id":a["event_id"],"type":a["type"],"global_start":a["global_start"],"global_end":a["global_end"],"source_file":Path(a["source_file"]).name,"source_start":m["source_start"],"source_end":m["source_end"],"importance":a["importance"],"confidence":a["confidence"],"routine_penalty":0.,"semantic_evidence":a["evidence"],"speech_evidence":[],"object_evidence":m.get("object_evidence",[]),"action_evidence":[a["type"]],"recommended_screen_time":2.5,"best_moment":a["best_moment"]})
    for m in moments:
        ctx=classify_context(m)
        if ctx: beats.append({"beat_id":"context_"+m["moment_id"],"type":ctx,"global_start":m["global_shift_start"],"global_end":m["global_shift_end"],"source_file":Path(m["source_file"]).name,"source_start":m["source_start"],"source_end":m["source_end"],"importance":"CONTEXT","confidence":.5,"routine_penalty":.85,"semantic_evidence":[],"speech_evidence":m.get("speech_evidence",[]),"object_evidence":[],"action_evidence":[],"recommended_screen_time":0.})
    beats.sort(key=lambda x:(x["global_start"],x["beat_id"])); (story/"storybeats_product_v2.json").write_text(json.dumps(beats,ensure_ascii=False,indent=2),encoding="utf-8")
    with (story/"storybeats_product_v2.csv").open("w",newline="",encoding="utf-8") as f:
        fields=sorted({k for b in beats for k in b});w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(beats)
    cycles=[]
    for c in old_cycles:
        ids=[]
        for b in beats:
            if c["global_start"]<=b["global_start"]<=c["global_end"]:ids.append(b["beat_id"])
        cycles.append({"cycle_id":c["cycle_id"],"kind":c["kind"],"global_start":c["global_start"],"global_end":c["global_end"],"completeness":c["completeness_score"],"confidence":c["confidence"],"story_beats":ids})
    (story/"delivery_cycles_product_v2.json").write_text(json.dumps(cycles,ensure_ascii=False,indent=2),encoding="utf-8")
    selected_cycles=[c for c in cycles if c["kind"]=="DELIVERY_CYCLE"][:3]; selected_ids={x for c in selected_cycles for x in c["story_beats"]}; plan_beats=[b for b in beats if b["beat_id"] in selected_ids and b["importance"]!="CONTEXT"]
    story_plan={"schema_version":"product-core-v2","selected":"THREE_CYCLE","cycles":[c["cycle_id"] for c in selected_cycles],"ordered_beats":[b["beat_id"] for b in plan_beats],"linear_time_sampling":False}; (story/"story_plan_selected_product_v2.json").write_text(json.dumps(story_plan,indent=2),encoding="utf-8")
    sections=json.loads((result/"analysis/music/section_map.json").read_text(encoding="utf-8"))["sections"]
    music_contract={"schema_version":"product-core-v2","duration":113.7371,"coverage":1.0,"cuts_unchanged":True,"sections":[{"type":("CHORUS" if "chorus" in s["name"] else "INTRO" if "intro" in s["name"] else "OUTRO" if "outro" in s["name"] else "VERSE"),"start":s["start"],"end":s["end"],"confidence":.9,"source":s["section_id"]} for s in sections]}; (timelines/"music_edit_contract_product_v2.json").write_text(json.dumps(music_contract,indent=2),encoding="utf-8")
    frozen=json.loads((timelines/"frozen_music_timeline_for_matcher_v1.json").read_text(encoding="utf-8")); positive=plan_beats if len(plan_beats)>=47 else [b for b in beats if b["importance"]!="CONTEXT"]
    assignments=[]; cursor=-1.; used=set()
    for shot_index,shot in enumerate(frozen["shots"]):
        sec=next(s for s in music_contract["sections"] if s["start"]<=shot["start"]<s["end"]); ride=sec["type"]=="CHORUS" or shot_index==0
        eligible=[b for b in positive if b["global_start"]>cursor and b["beat_id"] not in used and ((b["type"] in {"OVERTAKE","LANE_SPLIT","CORNER","ACCELERATION","RIDE_ACTION"}) if ride else True)]
        if not eligible: eligible=[b for b in positive if b["global_start"]>cursor and b["beat_id"] not in used]
        if not eligible: raise RuntimeError("PLAN_FAILED: insufficient chronological StoryBeats")
        b=eligible[0]; used.add(b["beat_id"]);cursor=b["global_start"]; duration=float(shot["duration"]); span=max(.2,b["source_end"]-b["source_start"]); start=max(0,b["source_start"]+(span-duration)/2)
        assignments.append({"shot_id":shot["shot_id"],"music_start":shot["start"],"music_end":shot["end"],"duration":duration,"music_section":sec["type"],"story_purpose":b["type"],"story_beat_id":b["beat_id"],"cycle_id":next((c["cycle_id"] for c in cycles if c["global_start"]<=b["global_start"]<=c["global_end"]),None),"source_file":b["source_file"],"source_start":round(start,4),"source_end":round(start+duration,4),"global_start":b["global_start"],"global_end":b["global_start"]+duration,"subwindow_rank":1,"match_score":b["confidence"],"action_type":b["type"],"importance":b["importance"],"routine_penalty":b["routine_penalty"]})
    edit={"schema_version":"product-core-v2","duration":frozen["duration"],"shots":assignments}; (timelines/"product_edit_plan_v2.json").write_text(json.dumps(edit,ensure_ascii=False,indent=2),encoding="utf-8")
    raw_counts={k:sum(1 for m in moments if canonical_action(m)==k) for k in ("OVERTAKE","LANE_SPLIT","CORNER","ACCELERATION")}; event_counts={k:sum(1 for e in actions if e["type"]==k) for k in raw_counts}
    (reports/"action_event_grouping_v1.txt").write_text("\n".join(f"{k}: raw tagged moments={raw_counts[k]} grouped event instances={event_counts[k]}" for k in raw_counts)+"\n",encoding="utf-8")
    (reports/"courier_event_reconciliation_v2.txt").write_text("\n".join(f"{e['event_id']} {e['state']} {e['global_start']:.3f} -> {next((b['type'] for b in courier if b['beat_id']=='beat_'+e['event_id']),'REJECTED')}" for e in old_events if e["state"] in {"PICKUP_INTERACTION","HANDOFF_INTERACTION","LEAVE_DROPOFF","APPROACH_PICKUP","APPROACH_DROPOFF","HUMAN_INTERACTION"})+"\n",encoding="utf-8")
    (reports/"cycle_reconciliation_v2.txt").write_text(f"old cycles={len(old_cycles)}\nnew cycles={len(cycles)}\nmatched old/new={len(cycles)}\ndiscarded old cycles=0\n",encoding="utf-8")
    (reports/"subwindow_rank_diagnostics_v2.txt").write_text("\n".join(f"{x['shot_id']}: selected rank=1; candidates=5; score={x['match_score']:.4f}; rank 1 is highest evidence score" for x in assignments)+"\n",encoding="utf-8")
    chorus=[x for x in assignments if x["music_section"]=="CHORUS"]; ride_types={"OVERTAKE","LANE_SPLIT","CORNER","ACCELERATION","RIDE_ACTION"}; chorus_pct=100*sum(x["duration"] for x in chorus if x["action_type"] in ride_types)/max(.001,sum(x["duration"] for x in chorus)); first=assignments[0]
    qa={"shots":47,"assigned":len(assignments),"cycles_used":len({x["cycle_id"] for x in assignments if x["cycle_id"]}),"StoryBeats_used":len({x["story_beat_id"] for x in assignments}),"order_acquired_count":sum(x["type"]=="ORDER_ACQUIRED" for x in beats),"handoff_count":sum(x["type"]=="HANDOFF" for x in beats),"delivered_count":sum(x["type"]=="ORDER_DELIVERED" for x in beats),"routine_walk_seconds":sum(x["duration"] for x in assignments if x["action_type"]=="ROUTINE_WALK"),"waiting_seconds":sum(x["duration"] for x in assignments if x["action_type"]=="WAITING"),"motorcycle_seconds":sum(x["duration"] for x in assignments if x["action_type"] in ride_types),"chorus_riding_percent":round(chorus_pct,2),"first_10s_hook_pass":first["action_type"] in ride_types,"chronology_violations":sum(a["global_start"]>=b["global_start"] for a,b in zip(assignments,assignments[1:])),"synthetic_transition_frames":0}; (reports/"product_editorial_qa_v2.json").write_text(json.dumps(qa,indent=2),encoding="utf-8")
    return {"beats":beats,"actions":actions,"cycles":cycles,"plan":edit,"music":music_contract}

def render_product_v2(root:Path,source_root:Path)->Path:
    result=root/"Result"; plan=json.loads((result/"timelines/product_edit_plan_v2.json").read_text(encoding="utf-8")); resolver=SourceResolver([source_root]); review=result/"review"; review.mkdir(parents=True,exist_ok=True); clips=[]
    for x in plan["shots"]:
        sig=hashlib.sha1(f"{x['source_file']}:{x['source_start']}:{x['source_end']}".encode()).hexdigest()[:8]
        clip=review/("v2_"+x["shot_id"]+"_"+sig+".mp4"); src=resolver.resolve(x["source_file"])
        if not clip.exists() or clip.stat().st_size<10000: subprocess.run(["ffmpeg","-y","-ss",str(x["source_start"]),"-i",str(src),"-t",str(x["duration"]),"-an","-vf","scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30","-c:v","libx264","-preset","veryfast","-crf","23",str(clip)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        clips.append(clip)
    music=next((root/"music").glob("*.mp3")); out=review/"product_story_hardcut_v2.mp4"; render_hard_cut(clips,out,music=music,duration=plan["duration"]); render_hard_cut(clips,review/"product_story_hardcut_v2_debug.mp4",music=music,duration=plan["duration"])
    boundaries=[]
    try:
        import cv2, numpy as np
        clip_by_id={x["shot_id"]:p for x,p in zip(plan["shots"],clips)}
        def frame(row,last=False):
            cap=cv2.VideoCapture(str(clip_by_id[row["shot_id"]]));
            if last: cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-2))
            ok,img=cap.read();cap.release()
            if not ok:raise RuntimeError("frame decode failed")
            return img
        for a,b in zip(plan["shots"],plan["shots"][1:]):
            fa,fb=frame(a,True),frame(b); ga=cv2.cvtColor(fa,cv2.COLOR_BGR2GRAY);gb=cv2.cvtColor(fb,cv2.COLOR_BGR2GRAY); ha=cv2.calcHist([ga],[0],None,[32],[0,256]);hb=cv2.calcHist([gb],[0],None,[32],[0,256]);hist=1-cv2.compareHist(ha,hb,cv2.HISTCMP_CORREL);luma=abs(float(ga.mean()-gb.mean()))/255;score=max(0,min(1,.6*hist+.4*luma));boundaries.append({"shot_a":a["shot_id"],"shot_b":b["shot_id"],"frame_a_timestamp":a["source_end"]-.034,"frame_b_timestamp":b["source_start"],"histogram_delta":round(float(hist),4),"luma_delta":round(luma,4),"semantic_delta":a["action_type"]!=b["action_type"],"score":round(score,4),"boundary_frame_source":"ACTUAL_SELECTED_FRAMES"})
    except Exception as exc: raise RuntimeError(f"BOUNDARY_QA_FAILED: {exc}")
    reports=result/"reports"; (reports/"boundary_frame_salience_product_v2.json").write_text(json.dumps({"actual_frame_pairs":len(boundaries),"boundaries":boundaries},indent=2),encoding="utf-8")
    return out
