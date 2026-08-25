from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import atomic_json

DURATIONS = [.5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 7, 10]


def _frame(path: Path, at: float) -> np.ndarray | None:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1",
           "-vf", "scale=160:90,format=gray", "-f", "rawvideo", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=30, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(90, 160).astype(np.float32) if len(raw) == 14400 else None
    except (subprocess.SubprocessError, ValueError):
        return None


def _metrics(frame: np.ndarray, previous: np.ndarray | None) -> dict[str, float]:
    brightness = float(frame.mean() / 255)
    gx, gy = np.abs(np.diff(frame, axis=1)).mean()/64, np.abs(np.diff(frame, axis=0)).mean()/64
    sharpness = min(1., float(gx + gy))
    motion = min(1., float(np.abs(frame - previous).mean()/55)) if previous is not None else .35
    top, middle, bottom = frame[:30].mean(), frame[30:60].mean(), frame[60:].mean()
    bike = min(1., max(0., float((bottom-middle+18)/100)))
    forward = min(1., max(0., 1-bike*.7))
    darkness = min(1., max(0., (.24-brightness)/.24))
    occlusion = float((frame < 8).mean())
    framing = min(1., max(0., .58*forward + .22*sharpness + .2*(1-darkness) - .35*occlusion))
    return {"brightness": brightness, "darkness": darkness, "sharpness": sharpness, "blur": 1-sharpness,
            "edge_density": min(1., sharpness), "motion": motion, "bike_fraction": bike,
            "forward_view_fraction": forward, "ground_fraction": .33, "sky_fraction": .2,
            "occlusion_fraction": occlusion, "framing_quality": framing,
            "camera_tilt": float((top-bottom)/12), "camera_roll": float((frame[:,:80].mean()-frame[:,80:].mean())/12)}


def build_dataset(index_path: Path, proxy_path: Path, output: Path, samples_per_source: int = 8) -> dict[str, Any]:
    index = json.loads(index_path.read_text(encoding="utf-8"))["files"]
    config_hash = hashlib.sha256(json.dumps({"samples": samples_per_source, "version": "visual-v1"}).encode()).hexdigest()[:24]
    manifest_path, moments_path = output / "dataset" / "dataset_manifest.json", output / "dataset" / "moments.json"
    if manifest_path.exists() and moments_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        fingerprints = [{"path": x["path"], "size": x["size"], "mtime_ns": x["mtime_ns"]} for x in index]
        if cached.get("config_hash") == config_hash and cached.get("source_fingerprints") == fingerprints:
            moments = json.loads(moments_path.read_text(encoding="utf-8"))["moments"]
            source_duration = {x["path"]: float(x["duration"]) for x in index}
            for moment in moments:  # Contract-only migration: feature samples and apex remain unchanged.
                apex = float(moment["motion"]["apex_time"]); limit = source_duration[moment["source"]]
                moment["candidate_start"] = round(max(0., apex-6), 4)
                moment["candidate_end"] = round(min(limit, apex+6), 4)
                moment["candidate_duration"] = round(moment["candidate_end"]-moment["candidate_start"], 4)
            return {**cached, "moments": moments, "cache_hit": True, "contract_migration": "search-region-12s-v1"}
    proxy_doc = json.loads(proxy_path.read_text(encoding="utf-8"))
    safe = {x["mp4"].lower(): x["lrv"] for x in proxy_doc["pairs"] if x.get("proxy_safe")}
    moments, source_rows = [], []
    features_dir = output / "dataset" / "moment_features"
    features_dir.mkdir(parents=True, exist_ok=True)
    for media in index:
        original, duration = Path(media["path"]), float(media["duration"])
        decode = Path(safe.get(str(original).lower(), str(original)))
        mode = "validated_lrv" if str(original).lower() in safe else "sparse_original"
        count = max(1, min(samples_per_source, int(duration // 3)))
        times = np.linspace(min(1., duration*.1), max(min(1., duration*.1), duration-1), count)
        rows, previous = [], None
        for at in times:
            frame = _frame(decode, float(at))
            if frame is None: continue
            values = _metrics(frame, previous)
            previous = frame
            rows.append({"time": float(at), **values})
        np.savez_compressed(features_dir / f"{original.stem}.npz",
                            **{key: np.asarray([r[key] for r in rows]) for key in rows[0]} if rows else {"time": np.array([])})
        source_rows.append({"source": str(original), "duration": duration, "analysis_input": str(decode),
                            "decode_mode": mode, "sample_count": len(rows)})
        for row in rows:
            start, end = max(0., row["time"]-6), min(duration, row["time"]+6)
            if end-start < .5: continue
            action = min(1., .65*row["motion"] + .2*abs(row["camera_roll"])/10 + .15*row["edge_density"])
            adjustment = min(1., abs(row["camera_roll"])/12 + row["occlusion_fraction"])
            interest = min(1., .42*action + .28*row["framing_quality"] + .18*row["sharpness"] + .12*(1-row["darkness"]) - .3*adjustment)
            primary = "CORNER" if abs(row["camera_roll"]) > 2 else ("ROAD_ACTION" if action > .45 else "ROAD_CRUISE")
            if row["darkness"] > .45: primary = "NIGHT"
            apex = float(row["time"])
            sub = []
            for d in DURATIONS:
                if d <= end-start:
                    a = min(max(start, apex-d*.55), end-d)
                    sub.append({"start": round(a, 4), "end": round(a+d, 4), "duration": d,
                                "score": round(interest, 4), "action_apex": round(apex, 4)})
            moments.append({"moment_id": f"mom_{len(moments)+1:06}", "source": str(original),
                            "candidate_start": round(start, 4), "candidate_end": round(end, 4),
                            "candidate_duration": round(end-start, 4), "best_subwindows": sub,
                            "tags": [primary, "GENERIC_HIGH_MOTION" if action > .45 else "GENERIC_LOW_MOTION"],
                            "scores": {"interest": round(interest,4), "action": round(action,4), "motion": round(row["motion"],4),
                            "novelty": round(row["motion"],4), "visual_quality": round(row["sharpness"]*(1-row["darkness"]),4),
                            "framing_quality": round(row["framing_quality"],4), "semantic_confidence": .35},
                            "motion": {"mean": round(row["motion"],4), "peak": round(action,4), "apex_time": round(apex,4),
                            "direction": "forward", "acceleration": 0.0},
                            "framing": {k: round(row[k],4) for k in ("bike_fraction","forward_view_fraction","camera_tilt","camera_roll","framing_quality")},
                            "semantic": {"primary": primary, "confidence": .35, "inference_only": True},
                            "technical": {"blur_fraction": round(row["blur"],4), "dark_fraction": round(row["darkness"],4),
                            "occlusion_fraction": round(row["occlusion_fraction"],4), "camera_adjustment_probability": round(adjustment,4)},
                            "provenance": {"analysis_input": str(decode), "decode_mode": mode, "sample_time": round(row["time"],4)}})
    fingerprint_data = [{"path": x["path"], "size": x["size"], "mtime_ns": x["mtime_ns"]} for x in index]
    dataset = {"schema_version": "1.0", "dataset_version": "moto-dataset-v1", "created_at": datetime.now(timezone.utc).isoformat(),
               "source_fingerprints": fingerprint_data, "analyzer_versions": {"visual": "sparse-gray-v1", "speech_metadata": "existing-v1"},
               "feature_versions": {"framing": "v1", "motion": "v1"}, "config_hash": config_hash,
               "music_independent": True, "sources": source_rows, "moments": moments}
    atomic_json(output / "dataset" / "footage_index.json", {"sources": source_rows})
    atomic_json(output / "dataset" / "moments.json", {"moments": moments})
    atomic_json(output / "dataset" / "dataset_manifest.json", {k:v for k,v in dataset.items() if k != "moments"} | {"moment_count": len(moments)})
    (output / "dataset" / "embeddings").mkdir(parents=True, exist_ok=True)
    return dataset


def exact_window(moment: dict, duration: float, impact_offset: float = 0.) -> dict | None:
    if duration > moment["candidate_duration"] + 1e-6: return None
    apex = moment["motion"]["apex_time"]
    start = apex-impact_offset
    start = min(max(moment["candidate_start"], start), moment["candidate_end"]-duration)
    penalties = moment["technical"]
    breakdown = {"interest": moment["scores"]["interest"], "action": moment["scores"]["action"],
                 "framing": moment["scores"]["framing_quality"], "visual": moment["scores"]["visual_quality"],
                 "camera_adjustment_penalty": -penalties["camera_adjustment_probability"]*.3,
                 "blur_penalty": -penalties["blur_fraction"]*.15, "occlusion_penalty": -penalties["occlusion_fraction"]*.4}
    return {"source_in": round(start,4), "source_out": round(start+duration,4), "duration": round(duration,4),
            "action_apex": apex, "score_breakdown": breakdown, "window_score": round(sum(breakdown.values())/4,4)}
