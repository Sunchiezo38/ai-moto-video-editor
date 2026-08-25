from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_review_manifests(output: Path) -> tuple[Path, Path]:
    timeline = _load(output / "timelines" / "final_timeline.json")
    index_path = output / "analysis" / "speech_index.json"
    speech_sources = _load(index_path).get("sources", []) if index_path.exists() else []
    by_source = {source["source"].lower(): source.get("segments", []) for source in speech_sources}
    human = ["AI MOTO VIDEO EDITOR — HUMAN REVIEW MANIFEST", ""]
    diagnostics = ["AI MOTO VIDEO EDITOR — STORY DIAGNOSTICS", ""]
    for segment in timeline.get("segments", []):
        source_in, source_out = segment["source_in"], segment["source_out"]
        overlaps = [item for item in by_source.get(segment["source"].lower(), [])
                    if item.get("accepted") and item["end"] > source_in and item["start"] < source_out]
        speech_seconds = sum(max(0, min(source_out, item["end"]) - max(source_in, item["start"])) for item in overlaps)
        transcript = " ".join(item["text"] for item in overlaps).strip() or "[no accepted transcript]"
        duration = source_out - source_in
        reasons = "; ".join(segment.get("reason", []))
        human.extend([f"ID: {segment['id']}", f"SOURCE: {segment['source']}",
                      f"SOURCE TIME: {source_in:.2f}-{source_out:.2f}",
                      f"FINAL TIME: {segment['timeline_in']:.2f}-{segment['timeline_out']:.2f}",
                      f"DURATION: {duration:.2f}s", f"EVENT: {segment['event_type']}",
                      f"SCORE: {segment['interest_score']:.2f}", f"TRANSCRIPT: {transcript}",
                      f"AUTO REASON: {reasons}", "", "USER: KEEP / REJECT / SHORTEN / EXTEND",
                      "USER SCORE: 1-5", "ISSUES: BORING / BAD CUT / MISSED CONTEXT / WRONG EVENT / NAVIGATION / "
                      "BAD AUDIO / MUSIC TOO LOUD / MUSIC TOO QUIET / GOOD DIALOGUE / GOOD ROAD / OTHER",
                      "NOTE:", "", "---", ""])
        why = "coherent dialogue/context window" if speech_seconds else "story policy / road coverage"
        diagnostics.extend([f"{segment['id']}", f"duration: {duration:.2f}s",
                            f"event: {segment['event_type']}",
                            f"speech: {speech_seconds:.2f}s; non-speech: {max(0, duration-speech_seconds):.2f}s",
                            f"score: {segment['interest_score']:.2f}", f"reason: {reasons}",
                            "scene/motion density: unavailable in persisted v0.3 candidate schema",
                            f"why it stayed long: {why}; speech boundaries and target-duration policy", ""])
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    human_path, diagnostics_path = reports / "human_review.txt", reports / "story_diagnostics.txt"
    human_path.write_text("\n".join(human), encoding="utf-8")
    diagnostics_path.write_text("\n".join(diagnostics), encoding="utf-8")
    return human_path, diagnostics_path


def generate_full_shift_report(output: Path) -> Path:
    index = _load(output / "analysis" / "speech_index.json")
    semantics = _load(output / "analysis" / "speech_semantics_global.json")
    proxy = _load(output / "analysis" / "proxy_registry.json")
    totals, sources = index["totals"], index["sources"]
    asr_seconds = sum(float(x.get("processing_seconds", 0)) for x in sources)
    slowest = max(sources, key=lambda x: float(x.get("processing_seconds", 0)))
    fastest = min(sources, key=lambda x: float(x.get("processing_seconds", 0)))
    safe = sum(bool(x.get("proxy_safe")) for x in proxy["pairs"])
    lines = ["AI MOTO VIDEO EDITOR — FULL SHIFT PERFORMANCE", "",
             f"TOTAL SOURCE: {totals['source_duration']:.3f}s",
             f"FILES: {totals['source_files']}",
             "VAD TIME: included in faster-whisper processing time",
             f"ASR BASE TIME: {asr_seconds:.3f}s",
             f"TOTAL SPEECH: {totals['speech_duration']:.3f}s",
             f"SPEECH REGIONS: {totals['speech_regions']}",
             f"TRANSCRIPT WORDS: {totals['transcript_words']}",
             f"ASR BASE RTF: {asr_seconds/max(totals['source_duration'],.001):.4f}",
             f"LAST RESUME WALL TIME: {totals['processing_seconds']:.3f}s",
             f"SLOWEST SOURCE: {Path(slowest['source']).name} {slowest['processing_seconds']:.3f}s",
             f"FASTEST SOURCE: {Path(fastest['source']).name} {fastest['processing_seconds']:.3f}s",
             "GPU VS CPU: CUDA blocked by missing cublas64_12.dll/cuDNN; CPU int8 production fallback used",
             f"CACHE HITS: {totals['cache_hits']}/{totals['source_files']}", "",
             f"NAVIGATION PROMPTS: {semantics['navigation_prompts']}",
             f"NAVIGATION DURATION: {semantics['navigation_duration']:.3f}s",
             f"LRV VISUALLY PROXY-SAFE: {safe}/{len(proxy['pairs'])}",
             f"LRV BENCHMARK SPEEDUP: {proxy.get('benchmark',{}).get('measured_speedup','not measured')}x"]
    path = output / "reports" / "full_shift_performance.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
