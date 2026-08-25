from __future__ import annotations

REGISTRY = {
    "hard_cut": {"cost": 0.0, "supported": True},
    "flash_cut": {"cost": .25, "supported": True},
    "dip_to_black": {"cost": .2, "supported": True},
    "speed_ramp": {"cost": .35, "supported": True, "range": [.8, 1.4]},
}


def plan_effects(assignments: list[dict], slots: list[dict]) -> list[dict]:
    lookup = {x["slot_id"]: x for x in slots}; used = 0.
    result = []
    for i, item in enumerate(assignments):
        slot = lookup[item["slot_id"]]; effect = "hard_cut"; reason = "default"
        if slot["music"]["edit_role"] == "peak" and slot["music"]["anchor_salience"] > .86 and i % 9 == 0 and used+.25 <= 1:
            effect, reason, used = "flash_cut", "strong_peak_anchor", used+.25
        result.append({"slot_id": item["slot_id"], "transition_in": effect, "effect": "none", "cost": REGISTRY[effect]["cost"], "reason": reason})
    return result
