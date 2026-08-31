from __future__ import annotations
from typing import Any

TEMPORAL_PREFIXES=("OVERTAKE","LANE_SPLIT","CORNER","HANDOFF","PICKUP","ACCELERATION")
def migrate_dataset_v2_2(moment:dict[str,Any])->dict[str,Any]:
    """Adapt v2.2 evidence without copying temporal labels from duplicate peers."""
    out=dict(moment); out["schema_version"]="product-core-v1"
    semantic=dict(out.get("deep_semantics") or {}); labels=[str(x) for x in semantic.get("labels",[]) if not any(str(x).upper().startswith(p) for p in TEMPORAL_PREFIXES)]
    out["environment_labels"]=labels; out.pop("semantic_action_v2_2",None)
    out["temporal_observations"]=list(moment.get("temporal_observations") or [])
    return out
