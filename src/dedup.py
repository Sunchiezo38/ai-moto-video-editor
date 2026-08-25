from __future__ import annotations

from .models import Candidate


def temporal_deduplicate(items: list[Candidate], overlap_threshold: float = 0.55,
                         conversation_gap: float = 2.0) -> tuple[list[Candidate], list[Candidate]]:
    kept: list[Candidate] = []
    suppressed: list[Candidate] = []
    for candidate in sorted(items, key=lambda c: (c.source, c.start, -c.score)):
        match = next((k for k in kept if k.source == candidate.source and
                      max(0, min(k.end, candidate.end) - max(k.start, candidate.start)) /
                      max(0.001, min(k.duration, candidate.duration)) >= overlap_threshold), None)
        if match:
            winner, loser = (candidate, match) if candidate.score > match.score else (match, candidate)
            winner.start, winner.end = min(match.start, candidate.start), max(match.end, candidate.end)
            winner.reasons = sorted(set(match.reasons + candidate.reasons + ["temporal overlap merged"]))
            winner.tags = sorted(set(match.tags + candidate.tags))
            speech = match.speech_regions + candidate.speech_regions
            winner.speech_regions = sorted({(float(x["start"]), float(x["end"]), float(x.get("confidence", 0))): x
                                            for x in speech}.values(), key=lambda x: x["start"])
            winner.transcript_refs = sorted(set(match.transcript_refs + candidate.transcript_refs))
            winner.score_breakdown = {**match.score_breakdown, **candidate.score_breakdown}
            if winner is candidate:
                kept[kept.index(match)] = winner
            suppressed.append(loser)
        else:
            kept.append(candidate)
    return kept, suppressed
