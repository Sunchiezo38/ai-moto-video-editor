from __future__ import annotations

from .models import Candidate, Interval, MediaFile


def merge_intervals(items: list[Interval], gap: float = 2.0) -> list[Interval]:
    if not items:
        return []
    ordered = sorted(items, key=lambda x: x.start)
    merged = [Interval(ordered[0].start, ordered[0].end)]
    for item in ordered[1:]:
        if item.start <= merged[-1].end + gap:
            merged[-1].end = max(merged[-1].end, item.end)
        else:
            merged.append(Interval(item.start, item.end))
    return merged


def generate(media: MediaFile, nonsilent: list[Interval], scenes: list[float],
             base_offset: float = 0.0, max_duration: float = 45.0) -> list[Candidate]:
    seeds = [Interval(max(0, i.start - 2), min(media.duration - base_offset, i.end + 2)) for i in nonsilent]
    seeds += [Interval(max(0, t - 3), min(media.duration - base_offset, t + 5)) for t in scenes]
    if not seeds:
        seeds = [Interval(0, min(media.duration - base_offset, max_duration))]
    output: list[Candidate] = []
    for interval in merge_intervals(seeds, gap=2):
        cursor = interval.start
        while cursor < interval.end:
            end = min(interval.end, cursor + max_duration)
            speech_seconds = sum(max(0, min(end, n.end) - max(cursor, n.start)) for n in nonsilent)
            scene_count = sum(cursor <= s <= end for s in scenes)
            score = min(100.0, 25.0 + min(45.0, speech_seconds * 3) + min(30.0, scene_count * 6))
            reasons = ([f"audio activity {speech_seconds:.1f}s"] if speech_seconds else []) + ([f"scene changes {scene_count}"] if scene_count else [])
            if not reasons:
                reasons = ["fallback coverage; no strong signals"]
            output.append(Candidate(media.path, media.name, base_offset + cursor, base_offset + end,
                                    round(score, 2), reasons, [], event_type="road_normal",
                                    tags=["visual_or_audio_activity"],
                                    score_breakdown={"audio_activity": round(min(1.0, speech_seconds / 10), 3),
                                                     "visual_novelty": round(min(1.0, scene_count / 5), 3)}))
            cursor = end
    return output


def from_transcript(media: MediaFile, segment, semantic, pre_roll: float = 1.5,
                    post_roll: float = 2.0) -> Candidate:
    from .speech import expand_range
    start, end = expand_range(segment.start, segment.end, media.duration, pre_roll, post_roll)
    semantic_interest = semantic.confidence if semantic.accepted else 0.1
    sustained = min(1.0, (segment.end - segment.start) / 12)
    score = 35 + semantic_interest * 35 + segment.confidence * 15 + sustained * 15
    if not segment.accepted:
        score -= 25
    breakdown = {"speech_semantic_interest": round(semantic_interest, 3),
                 "speech_confidence": round(segment.confidence, 3),
                 "sustained_interest": round(sustained, 3),
                 "garbage_transcript_penalty": 1.0 if not segment.accepted else 0.0}
    return Candidate(media.path, media.name, start, end, round(max(0, min(100, score)), 2),
                     [f"speech: {segment.text[:100]}", f"semantic: {semantic.primary_type}"],
                     [{"start": segment.start, "end": segment.end, "confidence": segment.confidence}],
                     event_type=semantic.primary_type, tags=semantic.tags, score_breakdown=breakdown,
                     transcript_refs=[segment.id], auto_reason="independent ASR speech discovery")
