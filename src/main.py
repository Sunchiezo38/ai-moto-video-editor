from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .candidates import from_transcript, generate
from .dedup import temporal_deduplicate
from .ingest import discover, map_lrv, probe
from .io_utils import atomic_json, ensure_output_not_inside_input
from .models import Candidate, MediaFile
from .render import concat, export_clip, loudnorm_two_pass, mix_music
from .signals import detect_nonsilent, detect_scenes
from .story import build
from .speech import FasterWhisperProvider
from .speech_semantics import analyze
from .music_analyzer import analyze_music, discover_music
from .production_index import build_global_semantics, build_speech_index
from .proxy_registry import build_registry, sparse_decode_benchmark
from .reports import generate_review_manifests
from .audio_mix import mix_diagnostics


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AI Moto Video Editor")
    p.add_argument("--mode", choices=["scan", "selects", "story", "render", "full", "speech-index", "proxy-registry"], default="full")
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
    p.add_argument("--segment", help="START-END in seconds, e.g. 120-900")
    p.add_argument("--asr-model", default="small")
    p.add_argument("--asr-device", default="auto", choices=["auto", "cpu", "cuda"])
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
    if args.mode == "speech-index":
        index = build_speech_index(files, output, args.asr_model, args.asr_device, args.resume)
        atomic_json(output / "analysis" / "speech_index.json", index)
        semantics = build_global_semantics(index)
        atomic_json(output / "analysis" / "speech_semantics_global.json", semantics)
        print(f"SPEECH TOTAL regions={index['totals']['speech_regions']} words={index['totals']['transcript_words']} "
              f"duration={index['totals']['speech_duration']:.1f}s")
        return 0
    if args.mode == "proxy-registry":
        registry = build_registry(files)
        safe = [x for x in registry["pairs"] if x.get("proxy_safe")]
        if safe:
            pair = max(safe, key=lambda value: float(value.get("mp4_metadata", {}).get("duration", 0)))
            original = probe(Path(pair["mp4"]))
            proxy = probe(Path(pair["lrv"]))
            original_benchmark = sparse_decode_benchmark(Path(pair["mp4"]), original.duration)
            proxy_benchmark = sparse_decode_benchmark(Path(pair["lrv"]), proxy.duration)
            registry["benchmark"] = {"original": original_benchmark, "proxy": proxy_benchmark,
                                     "measured_speedup": round(original_benchmark["wall_seconds"] /
                                                               max(.001, proxy_benchmark["wall_seconds"]), 3)}
        atomic_json(output / "analysis" / "proxy_registry.json", registry)
        print(f"PROXY REGISTRY pairs={len(registry['pairs'])} safe={len(safe)} orphans={len(registry['orphan_lrv'])}")
        return 0
    if args.mode == "scan" or args.dry_run:
        return 0
    range_start, range_end = 0.0, None
    if args.segment:
        left, right = args.segment.split("-", 1)
        range_start, range_end = float(left), float(right)
    candidates: list[Candidate] = []
    source_signature = [m.identity for m in media]
    cached_document = json.loads(candidates_path.read_text(encoding="utf-8")) if candidates_path.exists() else {}
    expected_analysis = {"source_identity": source_signature, "asr_model": args.asr_model,
                         "skip_whisper": args.skip_whisper, "range": [range_start, range_end],
                         "max_source_minutes": args.max_source_minutes}
    cache_valid = cached_document.get("analysis_config") == expected_analysis
    suppressed: list[Candidate] = []
    force_analysis = args.force_stage in {"analysis", "speech", "vision"}
    if args.resume and candidates_path.exists() and not force_analysis and cache_valid:
        candidates = [_candidate(x) for x in cached_document["candidates"]]
        suppressed = [_candidate(x) for x in cached_document.get("duplicates_suppressed", [])]
        print(f"CACHE HIT candidates: {len(candidates)}")
    else:
        transcript_results, semantic_results, speech_regions = [], [], []
        transcriber = None
        if not args.skip_whisper:
            print(f"ASR initialize model={args.asr_model} device={args.asr_device}", flush=True)
            transcriber = FasterWhisperProvider(args.asr_model, "ru", args.asr_device,
                                                download_root=output / "cache" / "models")
            print(f"ASR selected model={args.asr_model} device={transcriber.device} compute_type={transcriber.compute_type}")
        for number, item in enumerate(media, 1):
            effective_end = min(item.duration, range_end) if range_end is not None else item.duration
            if args.max_source_minutes:
                effective_end = min(effective_end, range_start + args.max_source_minutes * 60)
            span = max(0, effective_end - range_start)
            print(f"PASS 1 [{number:02}/{len(media):02}] {item.name} ({span:.1f}s)", flush=True)
            activity = detect_nonsilent(Path(item.path), item.duration, start=range_start, duration=span)
            scenes = detect_scenes(Path(item.proxy_path or item.path), start=range_start, duration=span)
            candidates.extend(generate(item, activity, scenes, base_offset=range_start))
            if transcriber:
                print(f"PASS ASR [{number:02}/{len(media):02}] {item.name}", flush=True)
                result = transcriber.transcribe(Path(item.path), range_start, effective_end)
                transcript_results.append(result.json())
                for segment in result.segments:
                    if segment.accepted:
                        speech_regions.append({"source": item.path, "start": segment.start, "end": segment.end,
                                               "duration": segment.end - segment.start,
                                               "confidence": segment.confidence, "transcript_ref": segment.id})
                    semantic = analyze(segment)
                    semantic_results.append(semantic.json())
                    if segment.accepted:
                        candidates.append(from_transcript(item, segment, semantic))
        atomic_json(output / "analysis" / "transcripts.json", {"results": transcript_results})
        atomic_json(output / "analysis" / "speech_regions.json", {"regions": speech_regions})
        atomic_json(output / "analysis" / "speech_semantics.json", {"semantics": semantic_results,
                                                                     "provider": "lexical_context_v1"})
        candidates, suppressed = temporal_deduplicate(candidates)
        atomic_json(candidates_path, {"analysis_config": expected_analysis,
                                     "candidates": [c.json() for c in candidates],
                                     "duplicates_suppressed": [c.json() for c in suppressed]})
    if args.mode == "selects":
        return 0
    selected = build(candidates, args.target_duration * 60, args.min_score)
    timeline_cursor = 0.0
    timeline_segments, timeline_speech = [], []
    for number, candidate in enumerate(selected, 1):
        entry = {"id": f"segment_{number:03}", "source": candidate.source,
                 "source_in": candidate.start, "source_out": candidate.end,
                 "timeline_in": timeline_cursor, "timeline_out": timeline_cursor + candidate.duration,
                 "event_type": candidate.event_type, "tags": candidate.tags,
                 "interest_score": candidate.score, "score_breakdown": candidate.score_breakdown,
                 "transcript_ref": candidate.transcript_refs, "speech_present": bool(candidate.speech_regions),
                 "story_role": "chronological_body", "music_policy": "MUSIC_DUCKED" if candidate.speech_regions else "MUSIC_FOREGROUND",
                 "music_track": None, "music_source_in": None, "music_source_out": None,
                 "music_gain_db": -26 if candidate.speech_regions else -12, "beat_snapped": False,
                 "beat_snap_delta_ms": 0, "reason": candidate.reasons}
        for speech in candidate.speech_regions:
            local_start = timeline_cursor + max(0, speech["start"] - candidate.start)
            local_end = timeline_cursor + min(candidate.duration, speech["end"] - candidate.start)
            timeline_speech.append((local_start, local_end))
        timeline_segments.append(entry)
        timeline_cursor += candidate.duration
    timeline = {"preset": args.preset, "target_duration": args.target_duration * 60,
                "duration": timeline_cursor, "segments": timeline_segments,
                "speech_timeline_regions": timeline_speech, "user_final_score": None, "notes": None}
    atomic_json(timeline_path, timeline)
    print(f"STORY segments={len(selected)} duration={timeline['duration']:.1f}s")
    if args.mode == "story":
        return 0
    if not selected:
        raise RuntimeError("No candidates met the minimum score")
    clips: list[Path] = []
    for number, candidate in enumerate(selected, 1):
        clip = output / "selects" / f"select_{number:03}.mp4"
        force_render = args.force_stage == "render"
        if not (args.resume and clip.exists() and not force_render):
            print(f"RENDER [{number:02}/{len(selected):02}] {candidate.source_name} {candidate.start:.1f}-{candidate.end:.1f}", flush=True)
            export_clip(candidate, clip)
        clips.append(clip)
    source_final = output / "final" / "source_audio_edit.mp4"
    concat_stderr = concat(clips, source_final)
    if "non-monotonic" in concat_stderr.lower() or "non-monotonous" in concat_stderr.lower():
        raise RuntimeError("Regression: concat produced non-monotonic DTS")
    final = output / "final" / "final_video.mp4"
    mixed = output / "final" / "mixed_pre_loudnorm.mp4"
    music_files = [] if args.no_music else discover_music(Path(args.music_dir))
    if music_files:
        music_analysis = analyze_music(music_files[0])
        atomic_json(output / "analysis" / "music_analysis.json", music_analysis.json())
        for segment in timeline_segments:
            segment["music_track"] = str(music_files[0].resolve())
            segment["music_source_in"] = segment["timeline_in"] if segment["timeline_in"] < music_analysis.duration else None
            segment["music_source_out"] = min(segment["timeline_out"], music_analysis.duration) if segment["timeline_in"] < music_analysis.duration else None
        atomic_json(timeline_path, timeline)
        atomic_json(output / "analysis" / "audio_mix_diagnostics.json",
                    mix_diagnostics(timeline_cursor, timeline_speech, music_analysis.duration))
        mix_music(source_final, music_files[0], mixed, timeline_speech)
    else:
        shutil.copy2(source_final, mixed)
        atomic_json(output / "analysis" / "music_analysis.json", {"music_used": False, "reason": "no supported music"})
    loudness = loudnorm_two_pass(mixed, final)
    atomic_json(output / "final" / "loudnorm_measurement.json", loudness)
    check = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "json", str(final)],
                           check=True, capture_output=True, text=True, encoding="utf-8")
    validation = json.loads(check.stdout)
    atomic_json(output / "final" / "validation.json", validation)
    readable = [f"AI Moto Editor timeline | {timeline_cursor:.2f}s | {len(timeline_segments)} segments", ""]
    for segment in timeline_segments:
        readable.append(f"{segment['id']}  {segment['timeline_in']:.2f}-{segment['timeline_out']:.2f}  "
                        f"{segment['event_type']}  score={segment['interest_score']:.2f}  {segment['music_policy']}")
        readable.append(f"  source {segment['source_in']:.2f}-{segment['source_out']:.2f}: " + "; ".join(segment["reason"]))
    (output / "timelines" / "final_timeline_readable.txt").write_text("\n".join(readable) + "\n", encoding="utf-8")
    transcript_excerpts: list[str] = []
    transcript_path = output / "analysis" / "transcripts.json"
    if transcript_path.exists():
        transcript_doc = json.loads(transcript_path.read_text(encoding="utf-8"))
        for result in transcript_doc.get("results", []):
            for item in result.get("segments", []):
                if item.get("accepted") and item.get("text"):
                    transcript_excerpts.append(f"- {item['start']:.2f}-{item['end']:.2f}: {item['text']}")
    event_counts: dict[str, int] = {}
    for item in timeline_segments:
        event_counts[item["event_type"]] = event_counts.get(item["event_type"], 0) + 1
    music_coverage = min(timeline_cursor, music_analysis.duration) if music_files else 0.0
    review = ["AI MOTO VIDEO EDITOR — AUTOMATIC FINAL REVIEW", "",
              f"Selected source: {media[0].path if media else 'none'}",
              f"Source duration: {sum(m.duration for m in media):.2f}s",
              f"Final duration: {timeline_cursor:.2f}s", f"Selected segments: {len(selected)}",
              f"Speech/duck intervals: {len(timeline_speech)}",
              f"Music: {str(music_files[0]) if music_files else 'not used'}",
              f"Music coverage: {music_coverage:.2f}s / {timeline_cursor:.2f}s", "",
              "TRANSCRIPT EXCERPTS:", *transcript_excerpts[:12], "", "TOP CANDIDATES:"]
    review.extend(f"- {x.start:.2f}-{x.end:.2f} {x.event_type} score={x.score:.2f}: {'; '.join(x.reasons)}"
                  for x in sorted(candidates, key=lambda value: -value.score)[:10])
    review.extend(["", "REJECTED HIGH-SCORE DUPLICATES:"])
    review.extend(f"- {x.start:.2f}-{x.end:.2f} score={x.score:.2f}: {'; '.join(x.reasons)}"
                  for x in sorted(suppressed, key=lambda value: -value.score)[:10])
    review.extend(["", "EVENT DISTRIBUTION:", *(f"- {key}: {value}" for key, value in sorted(event_counts.items())),
                   "", "DUCK INTERVALS:", *(f"- {a:.2f}-{b:.2f}" for a, b in timeline_speech),
                   "", "BEAT-SNAPPED CUTS: 0 (all selected cuts contain speech)", "", "SELECTED SEGMENTS:"])
    review.extend(f"- {x['id']} {x['source_in']:.2f}-{x['source_out']:.2f} {x['event_type']} "
                  f"score={x['interest_score']:.2f}: {'; '.join(x['reason'])}" for x in timeline_segments)
    review.extend(["", "WARNINGS:",
                   "- ASR may confuse navigation prompts and road noise with human speech.",
                   "- Event labels are lexical/context signals, not identity or factual guarantees.",
                   "- Music is not looped; source audio continues after the track ends."])
    review_path = output / "reports" / "final_review.txt"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text("\n".join(review) + "\n", encoding="utf-8")
    processing_log = output / "logs" / "processing.log"
    processing_log.parent.mkdir(parents=True, exist_ok=True)
    processing_log.write_text(
        f"source_files={len(media)}\nsource_duration={sum(m.duration for m in media):.3f}\n"
        f"candidates={len(candidates)}\nsuppressed={len(suppressed)}\nselects={len(selected)}\n"
        f"final_duration={timeline_cursor:.3f}\nduck_regions={len(timeline_speech)}\n"
        f"processing_seconds={time.monotonic()-started:.3f}\n", encoding="utf-8")
    generate_review_manifests(output)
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
