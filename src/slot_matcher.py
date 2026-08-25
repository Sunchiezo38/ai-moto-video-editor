from __future__ import annotations

from collections import Counter
from typing import Any

from .dataset_engine import exact_window


def match_slots(timeline: dict, moments: list[dict], seed: int = 20260826, top_k: int = 12) -> dict[str, Any]:
    usage, source_usage, assignments = Counter(), Counter(), []
    slots = sorted(timeline["slots"], key=lambda x: (-x["music"]["anchor_salience"], x["timeline_start"]))
    for slot in slots:
        options = []
        for moment in moments:
            window = exact_window(moment, slot["duration"], slot["music"]["impact_offset"])
            if not window: continue
            tags = set(moment["tags"]); preferred = set(slot["content_request"]["preferred_types"])
            semantic = .25 if tags & preferred else 0
            motion_fit = 1-abs(moment["scores"]["motion"]-slot["content_request"]["motion_target"])
            reuse = usage[moment["moment_id"]]*.55 + source_usage[moment["source"]]*.018
            hero = .25 if slot["music"]["edit_role"] == "peak" and "HERO_ACTION" in tags else 0
            score = window["window_score"] + semantic + motion_fit*.22 + hero - reuse
            options.append((score, moment, window, {"window": window["window_score"], "semantic_fit": semantic,
                            "motion_fit": round(motion_fit*.22,4), "hero_bonus": hero, "reuse_penalty": round(-reuse,4)}))
        options.sort(key=lambda x: (-x[0], x[1]["moment_id"]))
        if not options: continue
        score, moment, window, breakdown = options[0]
        usage[moment["moment_id"]] += 1; source_usage[moment["source"]] += 1
        assignments.append({"slot_id": slot["slot_id"], "timeline_in": slot["timeline_start"], "timeline_out": slot["timeline_end"],
                            "requested_duration": slot["duration"], "moment_id": moment["moment_id"], "source": moment["source"],
                            **window, "matched_tags": moment["tags"], "compatibility_score": round(score,4),
                            "score_breakdown": breakdown, "top_k_considered": min(top_k, len(options)), "merged_slots": []})
    assignments.sort(key=lambda x: x["timeline_in"])
    return {"schema_version": "1.0", "algorithm": "priority_global_with_reuse_penalties_v1", "seed": seed,
            "assignments": assignments, "reuse": dict(usage), "source_usage": dict(source_usage)}
