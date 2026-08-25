from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .candidates import generate
from .ingest import discover, map_lrv, probe
from .io_utils import atomic_json, ensure_output_not_inside_input
from .models import Candidate, MediaFile
from .render import concat, export_clip
from .signals import detect_nonsilent, detect_scenes
from .story import build


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Moto Video Editor")
    p.add_argument("--mode", choices=["scan", "selects", "story", "render", "full"], default="full")
    p.add_argument("--input", default=r"G:\DCIM\Camera01")
    p.add_argument("--output", default="Result")
    p.add_argument("--music-dir", default="music")
    p.add_argument("--preset", default="delivery_vlog")
    p.add_argument("--target-duration", type=float, default=12, help="minutes")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--file")
    p.add_argument("--skip-whisper", action="store_true")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--no-music", action="store_true")
    p.add_argument("--min-score", type=float, default=35)
    p.add_argument("--force-stage")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-source-minutes", type=float)
    return p


def _candidate(data: dict) -> Candidate:
    return Candidate(**data)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    started = time.monotonic()
    source, output = Path(args.input), Path(args.output)
    ensure_output_not_inside_input(source, output)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be available on PATH")
    output.mkdir(parents=True, exist_ok=True)
    index_path, candidates_path = output / "index.json", output / "analysis" / "candidates.json"
    timeline_path = output / "timelines" / "final_timeline.json"
    files = discover(source, args.limit, args.file)
    if not files:
        raise RuntimeError("No supported video files found")
    media: list[MediaFile] = []
    failures: list[dict[str, str]] = []
    for number, path in enumerate(files, 1):
        print(f"SOURCE INDEX [{number:02}/{len(files):02}] {path.name}", flush=True)
        try:
            item = probe(path)
            item.proxy_path = map_lrv(item)
            media.append(item)
        except Exception as exc:
            failures.append({"path": str(path), "error": str(exc)})
    atomic_json(index_path, {"files": [m.json() for m in media], "failed": failures})
    print(f"Indexed {len(media)} files, {sum(m.duration for m in media)/3600:.2f}h, {sum(m.size for m in media)/1e9:.2f} GB")
    if args.mode == "scan" or args.dry_run:
        return 0
    candidates: list[Candidate] = []
    if args.resume and candidates_path.exists() and not args.force_stage:
        candidates = [_candidate(x) for x in json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]]
        print(f"CACHE HIT candidates: {len(candidates)}")
    else:
        for number, item in enumerate(media, 1):
            span = min(item.duration, args.max_source_minutes * 60) if args.max_source_minutes else item.duration
            print(f"PASS 1 [{number:02}/{len(media):02}] {item.name} ({span:.1f}s)", flush=True)
            nonsilent = detect_nonsilent(Path(item.path), item.duration, duration=span)
            scenes = detect_scenes(Path(item.proxy_path or item.path), duration=span)
            candidates.extend(generate(item, nonsilent, scenes))
        atomic_json(candidates_path, {"candidates": [c.json() for c in candidates]})
    if args.mode == "selects":
        return 0
    selected = build(candidates, args.target_duration * 60, args.min_score)
    timeline = {"preset": args.preset, "target_duration": args.target_duration * 60,
                "duration": sum(c.duration for c in selected), "segments": [c.json() for c in selected],
                "user_final_score": None, "notes": None}
    atomic_json(timeline_path, timeline)
    print(f"STORY segments={len(selected)} duration={timeline['duration']:.1f}s")
    if args.mode == "story":
        return 0
    if not selected:
        raise RuntimeError("No candidates met the minimum score")
    clips: list[Path] = []
    for number, candidate in enumerate(selected, 1):
        clip = output / "selects" / f"select_{number:03}.mp4"
        if not (args.resume and clip.exists() and not args.force_stage):
            print(f"RENDER [{number:02}/{len(selected):02}] {candidate.source_name} {candidate.start:.1f}-{candidate.end:.1f}", flush=True)
            export_clip(candidate, clip)
        clips.append(clip)
    final = output / "final" / "final_video.mp4"
    concat(clips, final)
    check = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "json", str(final)],
                           check=True, capture_output=True, text=True, encoding="utf-8")
    validation = json.loads(check.stdout)
    atomic_json(output / "final" / "validation.json", validation)
    print(f"FINAL: {final.resolve()}")
    print(f"PROCESSING TIME: {time.monotonic()-started:.1f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

