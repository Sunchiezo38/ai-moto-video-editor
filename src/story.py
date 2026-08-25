from __future__ import annotations

from .models import Candidate


def build(candidates: list[Candidate], target_seconds: float, minimum_score: float = 35) -> list[Candidate]:
    eligible = [c for c in candidates if c.score >= minimum_score]
    ranked = sorted(eligible, key=lambda c: (-c.score, c.source_name, c.start))
    chosen: list[Candidate] = []
    duration = 0.0
    per_source: dict[str, int] = {}
    for candidate in ranked:
        if duration >= target_seconds and chosen:
            break
        if per_source.get(candidate.source, 0) >= 3:
            continue
        chosen.append(candidate)
        per_source[candidate.source] = per_source.get(candidate.source, 0) + 1
        duration += candidate.duration
    return sorted(chosen, key=lambda c: (c.source_name, c.start))

