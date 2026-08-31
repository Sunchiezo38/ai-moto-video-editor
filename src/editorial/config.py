from __future__ import annotations

KNOWN_COMPONENTS={"visual_quality","framing_quality","motion_shape_fit","action_level_fit","semantic_family_fit","apex_alignment","novelty","rarity","source_context_quality","tier_quality","diversity"}
KNOWN_PENALTIES={"duplicate_adjacent","same_source_adjacent","same_semantic_run","near_duplicate_adjacent","moment_reuse","subwindow_overlap","hero_consumed_by_normal","direction_conflict"}
def validate_config(config: dict) -> None:
    for variant,weights in config.get("weights",{}).items():
        unknown=set(weights)-KNOWN_COMPONENTS
        if unknown: raise ValueError(f"Unknown/unused weights in {variant}: {sorted(unknown)}")
    unknown=set(config.get("penalties",{}))-KNOWN_PENALTIES
    if unknown: raise ValueError(f"Unknown/unused penalties: {sorted(unknown)}")
    # Diversity and temporal penalties are consumed by the product matcher, never ignored.
    if any("diversity" not in w for w in config.get("weights",{}).values()):
        raise ValueError("Every matcher variant must declare consumed diversity weight")
