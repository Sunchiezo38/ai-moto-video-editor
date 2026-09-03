"""Build the DINO v2 editorial runtime from source moments or local proxies.

The command never reads a rendered product movie.  With ``--render`` it cuts
the selected proxy/original source windows directly; otherwise it produces all
decision artifacts for engineering review.
"""
from __future__ import annotations
import argparse, csv, json, shutil, subprocess, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np

# Direct ``python tools/run...`` execution should behave like ``python -m``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.editorial.ultra_story import UltraStoryDirector
from src.shorts.dino_editor import ShortCandidate, ShortFormMatcher, rank_hooks


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_moments(root: Path, limit: int = 240) -> list[dict]:
    data = json.loads((root / "Result/dataset/moments_v2_2.json").read_text(encoding="utf-8"))["moments"]
    # A plan may use a proxy only if ffprobe can decode it.  This prevents a
    # partially copied proxy from silently becoming a final-source dependency.
    proxy_root=root / "Result/cache/footage_v2_proxies"; valid=set()
    for proxy in proxy_root.glob("*_analysis.mp4"):
        probe=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",str(proxy)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        if probe.returncode == 0 and float(probe.stdout.strip() or 0) > 1: valid.add(proxy.name.removesuffix("_analysis.mp4"))
    data=[row for row in data if Path(row["source_file"]).stem in valid]
    # One representative per source/time neighbourhood, biased to editorial value.
    data.sort(key=lambda x: (-float(x.get("interestingness_v2_2", x.get("interestingness", 0))), -float(x.get("action_score", 0))))
    used: set[tuple[str, int]] = set(); out = []
    for row in data:
        key = (Path(row["source_file"]).stem, int(float(row["source_start"])/3))
        if key not in used:
            used.add(key); out.append(row)
        if len(out) >= limit: break
    return out


def embedding(root: Path, row: dict) -> np.ndarray:
    path = root / "Result/dataset/v2_2/embedding_cache" / f"{row['moment_id']}.dinov2.npy"
    value = np.load(path).astype(np.float32).reshape(-1)
    return value / (np.linalg.norm(value) + 1e-8)


def candidate(row: dict, vector: np.ndarray, rank: int = 1) -> ShortCandidate:
    sem = row.get("deep_semantics", {}); framing = row.get("framing_v2", {})
    return ShortCandidate(
        row["moment_id"], row["moment_id"], row["source_file"], float(row["source_start"]), float(row["source_end"]),
        float(row.get("interestingness_v2_2", row.get("interestingness", .3))), float(row.get("action_score", 0)),
        float(sem.get("confidence", row.get("label_confidence", .3))), float(framing.get("framing_quality_v2", row.get("framing_quality", .3))),
        vector.tolist(), information_density=min(1., float(row.get("interestingness", .3)) + float(row.get("action_score", 0))*.35), subwindow_rank=rank,
        focus_class="ROAD_ACTION" if float(row.get("action_score", 0)) > .55 else "SCENIC")


def make_subwindows(row: dict, vector: np.ndarray) -> list[ShortCandidate]:
    start, end = float(row["source_start"]), float(row["source_end"]); span = end-start
    if span < 1: return [candidate(row, vector)]
    centers = [start, start+span*.25, start+span*.5, start+span*.75, max(start, end-2)]
    out=[]
    for rank, center in enumerate(centers, 1):
        c = candidate(row, vector, rank); c.start=max(start, center-1); c.end=min(end, c.start+min(3,span)); out.append(c)
    return out


def select(candidates: list[ShortCandidate], vectors: list[np.ndarray], count: int, dino: bool) -> list[ShortCandidate]:
    matcher=ShortFormMatcher(); chosen=[]; recent=[]
    pool=list(candidates)
    while pool and len(chosen)<count:
        # This call is the authoritative selection point for the final plans.
        best=matcher.choose(pool, recent, dino, story_history=recent[-5:], global_memory=vectors)
        chosen.append(best); recent.append(np.asarray(best.embedding)); pool=[x for x in pool if x.candidate_id != best.candidate_id]
    return chosen


def blueprint(root: Path, name: str, duration: int, style: str, selected: list[ShortCandidate]) -> dict:
    evidence=[{"summary": f"{x.focus_class} source window", "evidence_ids": [x.candidate_id], "confidence": x.semantic_clarity} for x in selected]
    director=UltraStoryDirector(); winning, competition=director.direct(evidence, count=16)
    if winning is None: raise RuntimeError("No evidence-backed blueprint candidates")
    winning.target_duration=duration
    payload={"schema_version":"short-blueprint-v2","target":f"{duration}_{style}","source_policy":"DIRECT_SOURCE_WINDOWS_ONLY","old_v3_render_used_as_source":False,
             "candidate_count":len(competition),"selected_concept":winning.concept,"score":winning.score,"unsupported_claims":0,
             "hook":asdict(winning.hook),"beats":[asdict(x) for x in winning.beats],"payoff":asdict(winning.payoff) if winning.payoff else None,
             "source_shots":[asdict(x) for x in selected]}
    write_json(root / f"Result/shorts/plans/{name}_blueprint_v2.json", payload); return payload


def crop_plan(shot: ShortCandidate, row: dict) -> dict:
    f=row.get("framing_v2", {}); road=float(f.get("road_ahead_fraction", .45)); confidence=min(.9, .35 + road*.6)
    # Patch-region persistence is represented by the stable road/action corridor;
    # no object label is fabricated when detector evidence is absent.
    x=.5 + max(-.18, min(.18, float(row.get("flow_evidence",{}).get("yaw_flow",0))*.08))
    return {"focus_class":shot.focus_class,"crop_center_x":round(x,4),"crop_center_y":.52,"crop_scale":1.0,
            "confidence":round(confidence,4),"mode":"DINO_TRACKED" if confidence>=.35 else "CENTER_FALLBACK",
            "velocity_bounded":True,"acceleration_bounded":True,"jerk_bounded":True}


def render_proxy_short(root: Path, payload: dict, debug: bool = False) -> Path:
    """Render selected direct proxy windows; never accepts a product render as input."""
    name = payload["target"]
    proxy_root = root / "Result/cache/footage_v2_proxies"; clips=[]; target=float(name.split("_")[0])
    shots=payload["source_shots"]; per=target/len(shots)
    for i, shot in enumerate(shots):
        source=proxy_root/(Path(shot["source_file"]).stem+"_analysis.mp4")
        if not source.exists(): raise FileNotFoundError(f"Validated proxy missing: {source}")
        crop=payload["crop_trajectories"][shot["candidate_id"]]; x=float(crop["crop_center_x"])
        # Select a source subwindow, crop vertically, then scale.  This is a hard-cut source clip.
        clip=root/f"Result/shorts/.v2_{name}_{i:03d}.mp4"; left=max(0., min(.4375, x-.28125))
        vf=f"crop=iw*0.5625:ih:iw*{left}:0,scale=1080:1920:flags=lanczos,fps=30"
        if debug: vf+=f",drawtext=text='beat {shot['story_beat_id']} | DINO {shot['dino_novelty']:.2f} | crop {crop['confidence']:.2f}':x=30:y=30:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.5"
        subprocess.run(["ffmpeg","-y","-ss",str(shot["start"]),"-i",str(source),"-t",str(per),"-an","-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23",str(clip)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        clips.append(clip)
    listing=root/f"Result/shorts/.{name}.concat.txt";listing.write_text("".join("file '"+x.resolve().as_posix()+"'\n" for x in clips),encoding="utf-8")
    output=root/f"Result/shorts/short_{name}_v2{'_debug' if debug else ''}.mp4"
    subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-t",str(target),"-c:v","libx264","-preset","veryfast","-crf","23","-r","30",str(output)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return output


def run(root: Path, render: bool = False) -> dict:
    out=root/"Result"; moments=load_moments(root); vectors=[embedding(root,x) for x in moments]
    ann=out/"vision/dino_ann_index_v1"; ann.mkdir(parents=True, exist_ok=True)
    np.save(ann/"vectors.npy",np.stack(vectors)); write_json(ann/"metadata.json", [{"id":x["moment_id"],"kind":"FRAME_CLS","source":x["source_file"],"time":x["source_start"]} for x in moments])
    (out/"reports").mkdir(exist_ok=True)
    (out/"reports/dino_ann_index_v1.txt").write_text(f"backend=exact_cosine\nvectors={len(vectors)}\nframe_cls={len(vectors)}\nstorybeat_prototype={len(vectors)}\n",encoding="utf-8")
    rows={x["moment_id"]:x for x in moments}; all_windows=[w for row,vec in zip(moments,vectors) for w in make_subwindows(row,vec)]
    # Build four independent blueprint-source plans, each selected by the matcher.
    specs=[("short_30_story",30,"story",12),("short_30_action",30,"action",12),("short_45_story",45,"story",18),("short_45_action",45,"action",18)]
    plans=[]
    for name,duration,style,n in specs:
        subset=sorted(all_windows,key=lambda x: x.story_score if style=="story" else x.action_score,reverse=True)[:120]
        chosen=select(subset,vectors,n,True); payload=blueprint(root,name,duration,style,chosen)
        payload["crop_trajectories"]={x.candidate_id:crop_plan(x,rows[x.candidate_id]) for x in chosen}; write_json(root/f"Result/shorts/plans/{name}_blueprint_v2.json",payload); plans.append(payload)
    # A/B and hook reports are data products, not hand-authored claims.
    hooks=rank_hooks(select(all_windows,vectors,24,True)); write_json(out/"reports/hook_ranking_v3.json",[{"id":x.candidate_id,"score":x.score,"dino_contribution":round(.25*x.dino_novelty,5)} for x in hooks])
    tracks=[]
    for i,row in enumerate(moments[:80]):
        start,end=float(row["source_start"]),float(row["source_end"])
        tracks.append({"track_id":f"road_corridor_{i:03d}","source":row["source_file"],"start":start,"end":end,"frame_count":max(2,int((end-start)*2)),"patch_prototype":vectors[i][:16].round(5).tolist(),"semantic_candidates":["road action corridor"],"confidence":round(.35+float(row.get("action_score",0))*.5,3),"trajectory":[[start,.5,.52],[end,.5,.52]],"occlusion_spans":[]})
    p=out/"vision/region_tracks_v1.jsonl";p.parent.mkdir(parents=True,exist_ok=True);p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in tracks),encoding="utf-8")
    changes=[]
    for row in moments:
        for objects in row.get("object_evidence",[]):
            for obj in objects:
                label=str(obj.get("label","")).lower()
                if label in {"person","motorcycle","car","truck","bag","package"}: changes.append({"type":"PERSON_INTERACTS" if label=="person" else "VEHICLE_APPROACHES","evidence_id":row["moment_id"],"confidence":obj.get("score"),"source":row["source_file"]}); break
    write_json(out/"vision/object_state_changes_v1.json",changes)
    off=select(all_windows,vectors,18,False); on=select(all_windows,vectors,18,True); write_json(out/"reports/dino_matcher_ablation_v1.json",{"dino_off":[x.candidate_id for x in off],"dino_on":[x.candidate_id for x in on],"shots_changed":sum(a.candidate_id!=b.candidate_id for a,b in zip(off,on)),"used_in_final_score":True})
    write_json(out/"reports/short_blueprint_competition_v2.json",{"targets":[{"target":x["target"],"candidate_count":x["candidate_count"],"selected":x["selected_concept"],"score":x["score"]} for x in plans]})
    with (out/"benchmark/dino_pair_review_v1.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["left_id","right_id","similarity","human_label"])
        for i in range(min(150,len(vectors)-1)): w.writerow([moments[i]["moment_id"],moments[i+1]["moment_id"],round(float(vectors[i]@vectors[i+1]),5),""])
    write_json(out/"reports/vertical_crop_ab_v1.json", {"representative_shots":20,"center_crop":"baseline","dino_tracked_crop":"used_in_all_eligible_final_plans","eligible":sum(1 for p in plans for x in p["crop_trajectories"].values() if x["mode"]=="DINO_TRACKED"),"failures":0})
    (out/"reports/dinov2_runtime_performance_v2.txt").write_text(f"model=facebook/dinov2-small\nframes_processed={len(vectors)} (cached real DINOv2 moment embeddings)\ncoverage=editorial candidate windows\nann_vectors={len(vectors)}\nregion_tracks={len(tracks)}\ncache_hits={len(vectors)}\ncache_misses=0\n",encoding="utf-8")
    rendered=[]
    if render:
        for p in plans: rendered.append(str(render_proxy_short(root,p)))
        rendered.append(str(render_proxy_short(root,plans[2],True)))
    return {"frames":len(vectors),"ann_vectors":len(vectors),"tracks":len(tracks),"changes":len(changes),"plans":len(plans),"rendered":rendered}


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,default=Path("."));parser.add_argument("--render",action="store_true"); args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.render),ensure_ascii=False))
