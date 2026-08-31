from __future__ import annotations
from collections import defaultdict

CANONICAL={"OVERTAKE_LIKE":"OVERTAKE","LANE_SPLIT_LIKE":"LANE_SPLIT","CORNER_LIKE":"CORNER","ACCELERATION_LIKE":"ACCELERATION","GENERIC_ROAD_ACTION":"RIDE_ACTION"}

def canonical_action(moment:dict)->str|None:
    raw=moment.get("semantic_action_v2_2") or {}
    label=raw.get("label") if isinstance(raw,dict) else str(raw)
    return CANONICAL.get(str(label).upper())

def group_temporal_actions(moments:list[dict], gap:float=3.0)->list[dict]:
    buckets=defaultdict(list)
    for m in moments:
        label=canonical_action(m)
        if label:buckets[(m.get("source_file"),label)].append(m)
    events=[]
    for (source,label),rows in buckets.items():
        rows.sort(key=lambda x:float(x.get("source_start",0))); group=[]
        for m in rows:
            if group and float(m["source_start"])>float(group[-1]["source_end"])+gap:
                events.append(_merge(source,label,group)); group=[]
            group.append(m)
        if group:events.append(_merge(source,label,group))
    return sorted(events,key=lambda e:(e["global_start"],e["source_file"]))

def _merge(source,label,rows):
    return {"event_id":f"action_{label.lower()}_{rows[0]['moment_id']}","type":label,"source_file":source,"source_start":min(float(x["source_start"]) for x in rows),"source_end":max(float(x["source_end"]) for x in rows),"global_start":min(float(x.get("global_shift_start",x["source_start"])) for x in rows),"global_end":max(float(x.get("global_shift_end",x["source_end"])) for x in rows),"confidence":max(float(x.get("label_confidence",.5)) for x in rows),"importance":"HIGH" if label in {"OVERTAKE","LANE_SPLIT"} else "MEDIUM","evidence":[x["moment_id"] for x in rows],"best_moment":max(rows,key=lambda x:float(x.get("action_score",0)))["moment_id"]}

def reconcile_courier_events(events:list[dict])->list[dict]:
    mapping={"PICKUP_INTERACTION":"ORDER_ACQUIRED","HANDOFF_INTERACTION":"HANDOFF","LEAVE_PICKUP":"DEPART_PICKUP","LEAVE_DROPOFF":"ORDER_DELIVERED","APPROACH_PICKUP":"PICKUP_ESTABLISH","APPROACH_DROPOFF":"APPROACH_DROPOFF","HUMAN_INTERACTION":"UNUSUAL_HUMAN"}
    out=[]
    for e in events:
        kind=mapping.get(e.get("state"))
        if not kind:continue
        out.append({"beat_id":f"beat_{e['event_id']}","type":kind,"global_start":e["global_start"],"global_end":e["global_end"],"source_file":e["source_file"],"source_start":e["source_start"],"source_end":e["source_end"],"importance":"HIGH" if kind in {"ORDER_ACQUIRED","HANDOFF","ORDER_DELIVERED"} else "MEDIUM","confidence":e.get("state_confidence",.5),"routine_penalty":0.,"semantic_evidence":e.get("semantic_evidence",[]),"speech_evidence":e.get("speech_evidence",[]),"object_evidence":[],"action_evidence":[],"recommended_screen_time":2.5})
    return out

def classify_context(moment:dict)->str|None:
    motion=float(moment.get("action_score",0)); state=str(moment.get("story_state",""))
    if state in {"PICKUP_INTERACTION","HANDOFF_INTERACTION"} and motion<.15:return "WAITING"
    if motion<.12 and float(moment.get("human_score",0))>.2:return "ROUTINE_WALK"
    return None
