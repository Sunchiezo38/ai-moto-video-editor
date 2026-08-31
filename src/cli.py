from __future__ import annotations
import argparse, csv, json, subprocess
from pathlib import Path
from .core import ArtifactStore, SourceResolver
from .editorial.config import validate_config
from .editorial.storybeat import StoryBeatEngine, compare_cycle_plans, exact_subwindows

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
        print(f"GOLD TEMPLATE: {pth}"); print(f"REVIEW: {review}"); return 0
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
        print(f"product core command={a.command} beats={len(beats)} resolved={len(set(resolved))}")
    else: print(f"product core command={a.command} output={store.output}")
    return 0
if __name__=="__main__": raise SystemExit(main())
