from __future__ import annotations

import json
import time
from pathlib import Path

from .ingest import probe
from .io_utils import atomic_json, cache_key
from .speech import FasterWhisperProvider, TranscriptSegment, Word, validate_segment
from .speech_semantics import analyze, normalize_text, repetition_counts


def atomize_segments(segments: list[dict], max_duration: float = 30.0, gap: float = 1.5) -> list[dict]:
    output: list[dict] = []
    for segment in segments:
        words = segment.get("words", [])
        if segment["end"] - segment["start"] <= max_duration or not words:
            output.append(segment)
            continue
        groups: list[list[dict]] = [[]]
        group_start = words[0]["start"]
        previous_end = words[0]["start"]
        for word in words:
            if groups[-1] and (word["start"] - previous_end > gap or word["end"] - group_start > max_duration):
                groups.append([])
                group_start = word["start"]
            groups[-1].append(word)
            previous_end = word["end"]
        for number, group in enumerate(groups):
            if not group:
                continue
            item = dict(segment)
            item["id"] = f"{segment['id']}:atomic:{number}"
            item["start"], item["end"] = group[0]["start"], group[-1]["end"]
            item["text"] = "".join(word["word"] for word in group).strip()
            item["words"] = group
            item["atomic_parent"] = segment["id"]
            accepted, reasons = validate_segment(item["text"], item["end"] - item["start"],
                                                  item.get("avg_logprob"), item.get("no_speech_prob"))
            item["accepted"], item["rejection_reasons"] = accepted, reasons
            output.append(item)
    return sorted(output, key=lambda value: value["start"])


def _segment_from_json(value: dict) -> TranscriptSegment:
    value = dict(value)
    value.pop("atomic_parent", None)
    value["words"] = [Word(**word) for word in value.get("words", [])]
    return TranscriptSegment(**value)


def build_speech_index(files: list[Path], output: Path, model: str = "small", device: str = "cpu",
                       resume: bool = True) -> dict:
    cache_dir = output / "cache" / "speech"
    cache_dir.mkdir(parents=True, exist_ok=True)
    provider = FasterWhisperProvider(model, "ru", device, download_root=output / "cache" / "models")
    sources, hits, began = [], 0, time.monotonic()
    for number, path in enumerate(files, 1):
        media = probe(path)
        key = cache_key(media.identity, model, "ru", "vad=true", "word_timestamps=true", "batch_size=8")
        cache_path = cache_dir / f"{key}.json"
        print(f"SPEECH INDEX [{number:02}/{len(files):02}] {path.name}", flush=True)
        was_cached = resume and cache_path.exists()
        if was_cached:
            result = json.loads(cache_path.read_text(encoding="utf-8"))
            hits += 1
        else:
            transcript = provider.transcribe(path, 0, media.duration)
            result = transcript.json()
            atomic_json(cache_path, result)
        segments = result.get("segments", [])
        accepted = [x for x in segments if x.get("accepted")]
        if not accepted and media.duration > 20 and not result.get("fallback_reason"):
            print(f"  EMPTY BATCH FALLBACK: non-batched ASR {path.name}", flush=True)
            transcript = provider.transcribe(path, 0, media.duration, batched=False)
            result = transcript.json()
            result["fallback_reason"] = "batched ASR returned no accepted speech"
            atomic_json(cache_path, result)
            segments = result.get("segments", [])
            accepted = [x for x in segments if x.get("accepted")]
        if media.duration > 180 and not result.get("supplemental_tail_scanned"):
            tail_start = max(0, media.duration - 120)
            print(f"  TAIL SPEECH SCAN: {tail_start:.1f}-{media.duration:.1f}", flush=True)
            tail = provider.transcribe(path, tail_start, media.duration, batched=False)
            additions = []
            for candidate in tail.json().get("segments", []):
                overlap = any(max(0, min(candidate["end"], existing["end"]) - max(candidate["start"], existing["start"])) /
                              max(.001, min(candidate["end"] - candidate["start"], existing["end"] - existing["start"])) >= .5
                              for existing in segments)
                if not overlap:
                    additions.append(candidate)
            segments = sorted(segments + additions, key=lambda value: value["start"])
            result["segments"] = segments
            result["supplemental_tail_scanned"] = True
            result["supplemental_tail_added"] = len(additions)
            atomic_json(cache_path, result)
            accepted = [x for x in segments if x.get("accepted")]
        segments = atomize_segments(segments)
        accepted = [x for x in segments if x.get("accepted")]
        regions = [{"start": x["start"], "end": x["end"], "duration": x["end"] - x["start"],
                    "confidence": x.get("confidence", 0)} for x in accepted]
        sources.append({"source": str(path.resolve()), "duration": media.duration, "speech_regions": regions,
                        "speech_duration": sum(x["duration"] for x in regions),
                        "transcript_words": sum(len(x.get("text", "").split()) for x in accepted),
                        "segments": segments, "asr_model": model, "device": result.get("device"),
                        "compute_type": result.get("compute_type"), "cache_key": key,
                        "processing_seconds": result.get("processing_seconds", 0), "cache_hit": was_cached})
        partial = _index_document(sources, hits, time.monotonic() - began)
        atomic_json(output / "analysis" / "speech_index.json", partial)
    return _index_document(sources, hits, time.monotonic() - began)


def _index_document(sources: list[dict], hits: int, elapsed: float) -> dict:
    return {"sources": sources, "totals": {"source_files": len(sources),
            "source_duration": sum(x["duration"] for x in sources),
            "speech_duration": sum(x["speech_duration"] for x in sources),
            "speech_regions": sum(len(x["speech_regions"]) for x in sources),
            "transcript_words": sum(x["transcript_words"] for x in sources),
            "processing_seconds": elapsed, "cache_hits": hits}}


def build_global_semantics(index: dict) -> dict:
    segments = [_segment_from_json(item) for source in index["sources"] for item in source["segments"] if item.get("accepted")]
    counts = repetition_counts(segments)
    results = []
    for segment in segments:
        semantic = analyze(segment, counts.get(normalize_text(segment.text), 1)).json()
        semantic.update({"source": segment.source, "start": segment.start, "end": segment.end,
                         "duration": segment.end - segment.start, "text": segment.text})
        results.append(semantic)
    event_counts, event_duration = {}, {}
    for item in results:
        event = item["primary_type"]
        event_counts[event] = event_counts.get(event, 0) + 1
        event_duration[event] = event_duration.get(event, 0.0) + item["duration"]
    return {"provider": "lexical_context_v2", "prototype_version": "delivery_v2_2026-08-25",
            "segments": results, "event_counts": event_counts,
            "event_duration": {k: round(v, 3) for k, v in event_duration.items()},
            "navigation_prompts": event_counts.get("navigation_prompt", 0),
            "navigation_duration": round(event_duration.get("navigation_prompt", 0), 3),
            "low_confidence_count": sum(x["confidence"] < .35 for x in results)}
