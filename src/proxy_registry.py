from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .ingest import map_lrv, probe


def visual_signature(path: Path, timestamp: float, size: int = 32) -> np.ndarray:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{timestamp:.3f}",
           "-i", str(path), "-frames:v", "1", "-vf", f"scale={size}:{size},format=gray", "-f", "rawvideo", "-"]
    run = subprocess.run(cmd, check=True, capture_output=True)
    array = np.frombuffer(run.stdout, dtype=np.uint8).astype(np.float32)
    if array.size != size * size:
        raise RuntimeError(f"Could not decode validation frame: {path} @ {timestamp}")
    return array


def visual_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return round(float(np.dot(a, b) / denominator), 4) if denominator else 0.0


def validate_pair(mp4: Path, lrv: Path) -> dict:
    original, proxy = probe(mp4), probe(lrv)
    scores = []
    for fraction in (0.1, 0.5, 0.9):
        t_original, t_proxy = original.duration * fraction, proxy.duration * fraction
        scores.append({"fraction": fraction, "mp4_time": round(t_original, 3), "lrv_time": round(t_proxy, 3),
                       "similarity": visual_similarity(visual_signature(mp4, t_original), visual_signature(lrv, t_proxy))})
    duration_delta = proxy.duration - original.duration
    drift = abs(duration_delta)
    minimum_score = min(x["similarity"] for x in scores)
    safe = abs(duration_delta) <= 0.25 and drift <= 0.25 and minimum_score >= 0.72
    return {"mp4": str(mp4.resolve()), "lrv": str(lrv.resolve()), "status": "matched" if safe else "probable",
            "duration_delta": round(duration_delta, 4), "estimated_offset": 0.0,
            "drift_estimate": round(drift, 4), "visual_match_scores": scores, "proxy_safe": safe,
            "mp4_metadata": original.json(), "lrv_metadata": proxy.json()}


def build_registry(mp4_files: list[Path], validate_limit: int = 4) -> dict:
    rows, validated = [], 0
    all_lrv = sorted({p for mp4 in mp4_files for p in mp4.parent.glob("*.lrv")})
    used: set[Path] = set()
    for mp4 in mp4_files:
        metadata = probe(mp4)
        mapped = map_lrv(metadata)
        if not mapped:
            rows.append({"mp4": str(mp4.resolve()), "lrv": None, "status": "unmatched", "proxy_safe": False})
            continue
        lrv = Path(mapped)
        if lrv in used:
            rows.append({"mp4": str(mp4.resolve()), "lrv": str(lrv.resolve()), "status": "ambiguous", "proxy_safe": False})
            continue
        used.add(lrv)
        if validated < validate_limit:
            try:
                rows.append(validate_pair(mp4, lrv))
            except Exception as exc:
                rows.append({"mp4": str(mp4.resolve()), "lrv": str(lrv.resolve()), "status": "ambiguous",
                             "proxy_safe": False, "error": str(exc)})
            validated += 1
        else:
            proxy = probe(lrv)
            delta = proxy.duration - metadata.duration
            rows.append({"mp4": str(mp4.resolve()), "lrv": str(lrv.resolve()),
                         "status": "probable" if abs(delta) <= .25 else "ambiguous",
                         "duration_delta": round(delta, 4), "proxy_safe": False,
                         "reason": "naming/duration only; visual validation not run"})
    return {"pairs": rows, "orphan_lrv": [str(x.resolve()) for x in all_lrv if x not in used]}


def sparse_decode_benchmark(path: Path, duration: float, fps: float = 0.2, max_seconds: float = 60) -> dict:
    began = time.monotonic()
    tested_duration = min(duration, max_seconds)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-t", str(tested_duration), "-i", str(path),
           "-vf", f"fps={fps},scale=320:-2", "-f", "null", "-"]
    subprocess.run(cmd, check=True)
    elapsed = time.monotonic() - began
    return {"path": str(path.resolve()), "wall_seconds": round(elapsed, 3),
            "tested_duration": tested_duration, "expected_frames": round(tested_duration * fps), "scan_fps": fps}
