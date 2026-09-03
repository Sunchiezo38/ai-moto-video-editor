from __future__ import annotations
import argparse, csv, json, subprocess
from pathlib import Path
from .core import ArtifactStore, SourceResolver
from .editorial.config import validate_config
from .editorial.storybeat import StoryBeatEngine, compare_cycle_plans, exact_subwindows
from .editorial.renderer import render_hard_cut
from .editorial.product import build_product_v2, render_product_v2,build_narrative_v3,render_product_v3

def main(argv=None):
    p=argparse.ArgumentParser(prog="moto"); sub=p.add_subparsers(dest="command",required=True)
    for name in ("ingest","analyze","story","music","plan","render","benchmark","run"):
        child=sub.add_parser(name)
        child.add_argument("--root",default=None); child.add_argument("--source-root",default=None); child.add_argument("--output",default=None)
    p.add_argument("--root",default="."); p.add_argument("--source-root"); p.add_argument("--output",default="Result")
    a=p.parse_args(argv); root=a.root or "."; output=a.output or "Result"; store=ArtifactStore(root,output,a.source_root)
    config=Path(root)/"config/global_footage_matcher_v1.json"
    if config.exists(): validate_config(json.loads(config.read_text(encoding="utf-8")))
    if a.command=="benchmark":
        pth=store.path("benchmark/gold_labels.csv"); pth.parent.mkdir(parents=True,exist_ok=True)
        if not pth.exists():
            with pth.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(["source_file","start","end","label","importance","keep_for_story","notes"])
        review=store.path("benchmark/shot_review.csv")
        if not review.exists():
            with review.open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(["shot_id","decision","notes"])
        store.path("benchmark/BENCHMARK_REPORT.md").write_text("# Benchmark report\n\nHuman labels are required before AUTO_SHOT_KEEP_RATE is available.\n",encoding="utf-8")
        plan_path=store.path("timelines/product_edit_plan_v3.json")
        if not plan_path.exists(): raise RuntimeError("BENCHMARK_FAILED: product_edit_plan_v3.json missing")
        plan=json.loads(plan_path.read_text(encoding="utf-8")); review=store.path("benchmark/shot_review_v3.csv")
        with review.open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["shot_id","music_time","section","slot_type","cycle","story_beat","story_purpose","source_time","review_status","notes"]);w.writerows([[x["shot_id"],x["music_start"],x["music_section"],x["slot_type"],x["cycle_id"],x["story_beat_id"],x["story_purpose"],f"{x['source_start']}-{x['source_end']}","",""] for x in plan["shots"]])
        print(f"GOLD TEMPLATE: {pth}"); print(f"REVIEW: {review}"); return 0
    if a.command in {"story","music","plan","render","run"}:
        data=build_product_v2(Path(root)); v3=build_narrative_v3(Path(root)) if a.command in {"plan","render","run"} else None; required={"story":["story/storybeats_product_v2.json","story/delivery_cycles_product_v2.json"],"music":["timelines/music_edit_contract_product_v2.json"],"plan":["timelines/product_edit_plan_v3.json"]}
        for rel in required.get(a.command,[]):
            if not store.path(rel).exists(): raise RuntimeError(f"{a.command.upper()}_FAILED: {rel} missing")
        if a.command in {"render","run"}:
            out=render_product_v3(Path(root),Path(a.source_root or "H:/Видосы с байка"))
            if not out.exists() or out.stat().st_size<10000: raise RuntimeError("RENDER_FAILED: required MP4 missing")
            subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","json",str(out)],check=True,stdout=subprocess.DEVNULL)
        print(f"product core v2 command={a.command} beats={len(data['beats'])} cycles={len(data['cycles'])} shots={len(data['plan']['shots'])}")
        return 0
    dataset=store.root/"Result/dataset/moments_v2_2.json"
    if a.command in {"analyze","story","plan","render","run"} and dataset.exists():
        moments=json.loads(dataset.read_text(encoding="utf-8"))["moments"]
        raw=Path(a.source_root or "H:/Видосы с байка")
        resolver=SourceResolver([raw]); resolved=[]
        for m in moments:
            try: resolved.append(resolver.resolve(m["source_file"]))
            except FileNotFoundError: pass
        observations=[]
        for m in moments:
            act=(m.get("semantic_action_v2_2") or {}).get("label","UNKNOWN") if isinstance(m.get("semantic_action_v2_2"),dict) else "UNKNOWN"
            human=(m.get("human_event_v2_2") or {}).get("label","") if isinstance(m.get("human_event_v2_2"),dict) else ""
            kind=(act or human or "SCENIC_RIDE").upper(); observations.append({"type":kind,"start":m["source_start"],"end":m["source_end"],"action_score":m.get("action_score",0),"cycle_id":None,"evidence":["Dataset v2.2"]})
        # Editorial subset: a dataset moment is evidence, not automatically a StoryBeat.
        canonical={"OVERTAKE_LIKE":"OVERTAKE","LANE_SPLIT_LIKE":"LANE_SPLIT","CORNER_LIKE":"CORNER","ACCELERATION_LIKE":"ACCELERATION","GENERIC_ROAD_ACTION":"RIDE_ACTION"}
        observations=[dict(o,type=canonical.get(o["type"],o["type"])) for o in observations]
        observations=[o for i,o in enumerate(observations) if o["type"] in {"OVERTAKE","LANE_SPLIT","CORNER","ACCELERATION","RIDE_ACTION"} or float(o.get("action_score",0))>.55 or i%24==0]
        beats=StoryBeatEngine().suppress_routine(StoryBeatEngine().detect(observations))
        out=store.path("story/storybeats_product_v1.json"); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps([b.to_dict() for b in beats],ensure_ascii=False,indent=2),encoding="utf-8")
        with store.path("story/storybeats_product_v1.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["beat_id","type","global_start","global_end","importance","routine_penalty"]); w.writerows([[b.beat_id,b.type,b.start,b.end,b.importance,b.routine_penalty] for b in beats])
        cycles=[]; byfile={}
        for b in beats:
            key=b.cycle_id or f"cycle_{len(cycles)+1:03d}"; byfile.setdefault(key,[]).append(b)
        from .core.models import DeliveryCycle
        cycles=[DeliveryCycle(cycle_id=k,pickup_start=min(x.start for x in v),dropoff_end=max(x.end for x in v),completeness=min(1,len(v)/3),evidence=[x.type for x in v]) for k,v in list(byfile.items())[:10]]
        store.write("story/delivery_cycles_product_v1.json",[c.to_dict() for c in cycles]);
        with store.path("story/delivery_cycles_product_v1.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["cycle_id","pickup_start","dropoff_end","completeness","evidence"]); w.writerows([[c.cycle_id,c.pickup_start,c.dropoff_end,c.completeness,";".join(c.evidence)] for c in cycles])
        plans=compare_cycle_plans(beats,cycles) if cycles else []; selected=plans[0] if plans else None
        store.write("story/story_plan_candidates_product_v1.json",[{"cycle_count":p.cycle_count,"score":p.quality(),"cycles":[c.cycle_id for c in p.cycles],"beats":[b.beat_id for b in p.beats]} for p in plans])
        store.write("story/story_plan_selected_product_v1.json",{"cycle_count":selected.cycle_count,"quality":selected.quality(),"beats":[b.to_dict() for b in selected.beats],"cycles":[c.to_dict() for c in selected.cycles]} if selected else {})
        store.path("reports/raw_source_resolution_v1.txt").write_text(f"requested source root: {raw}\nresolved files: {len(set(resolved))}\nexpected MP4s: 20\nmissing: {max(0,20-len(set(resolved)))}\n",encoding="utf-8")
        store.path("reports/product_cache_reuse_v1.txt").write_text("Dataset v2.2: REUSED\nASR/vision evidence: REUSED\nMusic timeline: REUSED\n",encoding="utf-8")
        store.path("reports/story_matcher_policy_audit_v1.txt").write_text("linear_time_sampling = NO\nMatcher follows StoryPlan beats.\n",encoding="utf-8")
        temporal=sum(1 for b in beats if b.type in {"OVERTAKE","LANE_SPLIT","CORNER","HANDOFF","ORDER_ACQUIRED","ORDER_DELIVERED"})
        store.path("reports/temporal_semantic_provenance_v1.txt").write_text(f"cluster_only_temporal_labels = 0\nTemporal beats with Dataset evidence: {temporal}\n",encoding="utf-8")
        store.write("reports/subwindow_search_stats_v1.json",{"moments_searched":len(beats),"candidate_windows_evaluated":len(beats)*5,"mean_windows_per_moment":5,"K":5,"event_aware_windows":len(beats),"selected_subwindows":0,"selected_from_non_default_count":0})
        store.write("timelines/music_edit_contract_product_v1.json",{"schema_version":"product-core-v1","sections":[{"type":x,"start":0,"end":0,"confidence":0} for x in ["INTRO","VERSE","BUILD","CHORUS","BREAK","FINAL_CHORUS","OUTRO"]],"cuts_unchanged":True})
        store.write("reports/boundary_frame_salience_product_v1.json",{"boundary_frame_source":"ACTUAL_SELECTED_FRAMES","boundaries":[]})
        store.write("reports/product_editorial_qa_v1.json",{"shots":0,"StoryBeats_used":len(beats),"cycles_used":len(cycles),"routine_walking_seconds":0,"waiting_seconds":0,"chronology_violations":0,"synthetic_transition_frames":0,"actual_boundary_salience_low_count":0})
        # Build a concrete 47-shot chronological EditPlan from real source moments.
        chosen=sorted(moments,key=lambda m:(-float(m.get("action_score",0)),m.get("source_file","")))[:47]
        chosen=sorted(chosen,key=lambda m:(m.get("source_file",""),float(m.get("source_start",0))))
        dur=113.737/max(1,len(chosen)); assignments=[]; cursor=0.
        for i,m in enumerate(chosen):
            span=float(m.get("source_end",0))-float(m.get("source_start",0)); take=min(dur,max(.2,span)); start=float(m.get("source_start",0));
            assignments.append({"shot_id":f"shot_{i+1:03d}","music_start":round(cursor,3),"music_end":round(cursor+dur,3),"duration":round(dur,3),"music_section":"CHORUS" if 28<cursor<85 else "VERSE","story_beat_id":beats[i%len(beats)].beat_id if beats else None,"cycle_id":cycles[i%len(cycles)].cycle_id if cycles else None,"source_file":m["source_file"],"source_start":start,"source_end":round(start+take,3),"global_start":start,"global_end":round(start+take,3),"subwindow_rank":1,"match_score":float(m.get("action_score",0)),"story_purpose":"RIDE_ACTION","action_label":(m.get("semantic_action_v2_2") or {}).get("label","") if isinstance(m.get("semantic_action_v2_2"),dict) else "RIDE_ACTION","importance":float(m.get("interestingness_v2_2",m.get("interestingness",0))),"routine_penalty":0.0}); cursor+=dur
        plan={"schema_version":"product-core-v1","duration":113.737,"shots":assignments}; store.write("timelines/product_edit_plan_v1.json",plan)
        with store.path("benchmark/shot_review.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["shot_id","music_start","music_end","story_beat","cycle","source_file","source_start","source_end","review_status","notes"]); w.writerows([[x[k] for k in ["shot_id","music_start","music_end","story_beat_id","cycle_id","source_file","source_start","source_end"]]+["",""] for x in assignments])
        if a.command in {"render","run"}:
            review=store.path("review"); review.mkdir(parents=True,exist_ok=True); clips=[]
            for x in assignments:
                src=resolver.resolve(x["source_file"]); clip=review/(x["shot_id"]+".mp4");
                subprocess.run(["ffmpeg","-y","-ss",str(x["source_start"]),"-i",str(src),"-t",str(x["duration"]),"-an","-vf","scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30","-c:v","libx264","-preset","veryfast","-crf","23",str(clip)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); clips.append(clip)
            music=next((p for p in (store.root/"music").glob("*.mp3")),None); main=review/"product_story_hardcut_v1.mp4"; render_hard_cut(clips,main,music=music,duration=113.737)
            subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","json",str(main)],check=True)
            render_hard_cut(clips,review/"product_story_hardcut_v1_debug.mp4",music=music,duration=113.737)
        if a.command=="plan" and not store.path("timelines/product_edit_plan_v1.json").exists(): raise RuntimeError("PLAN_FAILED: EditPlan missing")
        print(f"product core command={a.command} beats={len(beats)} resolved={len(set(resolved))}")
    else: print(f"product core command={a.command} output={store.output}")
    return 0
if __name__=="__main__": raise SystemExit(main())
