from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from src.core.models import StoryBeat, DeliveryCycle, EditCandidate

HIGH={"ORDER_ACQUIRED","HANDOFF","ORDER_DELIVERED","DEPARTURE","OVERTAKE","LANE_SPLIT","CORNER","ACCELERATION","UNUSUAL_HUMAN"}
MEDIUM={"ARRIVE_PICKUP","PICKUP_ESTABLISH","ORDER_VISIBLE","RIDE_DEPARTURE","SCENIC_RIDE","APPROACH_DROPOFF","CUSTOMER_VISIBLE","DETAIL"}
ROUTINE={"ROUTINE_WALK","WAITING","PHONE_CHECK","GENERIC_INTERIOR","GENERIC_ROAD","UNKNOWN"}

def importance(kind: str, action: float=0.0, consequence: bool=False) -> tuple[float,float]:
    if consequence or kind in HIGH: return (max(.75,min(1.,.75+.25*action)),0.)
    if kind in MEDIUM: return (.45+.3*action, .1)
    return (.08+.12*action,.85)

class StoryBeatEngine:
    def detect(self, observations: list[dict[str,Any]]) -> list[StoryBeat]:
        beats=[]
        for i,o in enumerate(sorted(observations,key=lambda x: float(x.get("start",x.get("source_start",0))))):
            kind=str(o.get("type",o.get("event_type",o.get("story_state","UNKNOWN")))).upper()
            action=float(o.get("action_score",0)); imp,routine=importance(kind,action,bool(o.get("consequence")))
            beats.append(StoryBeat(beat_id=str(o.get("beat_id",f"beat_{i+1:04d}")),type=kind,start=float(o.get("start",o.get("source_start",0))),end=float(o.get("end",o.get("source_end",0))),importance=imp,cycle_id=o.get("cycle_id"),evidence=list(o.get("evidence",[])),routine_penalty=routine))
        return beats
    def suppress_routine(self, beats: list[StoryBeat], max_routine_seconds: float=8.) -> list[StoryBeat]:
        out=[]; routine=0.; last_routine_cycle=None
        for b in beats:
            if b.type in ROUTINE:
                if b.cycle_id==last_routine_cycle: continue
                if routine + max(0,b.end-b.start)>max_routine_seconds: continue
                routine += max(0,b.end-b.start); last_routine_cycle=b.cycle_id
            else: out.append(b)
        return out

@dataclass
class StoryPlan:
    beats: list[StoryBeat]=field(default_factory=list); cycles: list[DeliveryCycle]=field(default_factory=list); cycle_count: int=0
    def quality(self)->float:
        if not self.beats:return 0.
        novelty=len({b.type for b in self.beats})/max(1,len(self.beats)); consequence=sum(b.importance for b in self.beats)/len(self.beats)
        completion=sum(c.completeness for c in self.cycles)/max(1,len(self.cycles)); return round(.45*consequence+.25*novelty+.30*completion,4)

def compare_cycle_plans(beats:list[StoryBeat], cycles:list[DeliveryCycle], max_cycles:int=3)->list[StoryPlan]:
    ranked=sorted(cycles,key=lambda c:(-c.completeness,c.cycle_id))
    plans=[]
    for n in range(1,min(max_cycles,len(ranked))+1):
        chosen=ranked[:n]; ids={c.cycle_id for c in chosen}; selected=[b for b in beats if b.cycle_id in ids or b.type in {"SHIFT_HOOK","CLOSURE"}]
        plans.append(StoryPlan(selected,chosen,n))
    return sorted(plans,key=lambda p:(-p.quality(),p.cycle_count))

def exact_subwindows(moment: dict[str,Any], duration: float, step: float=.5, top_k:int=5)->list[EditCandidate]:
    lo=float(moment.get("start",moment.get("source_start",0))); hi=float(moment.get("end",moment.get("source_end",0)))
    if hi-lo<duration:return []
    apex=float(moment.get("action_apex_time",(lo+hi)/2)); out=[]; i=0; start=lo
    while start<=hi-duration+1e-6:
        end=start+duration; center=(start+end)/2; apex_fit=1-abs(apex-center)/max(duration,1e-6); quality=float(moment.get("framing_score",moment.get("technical_quality",.5))); score=.55*apex_fit+.45*quality
        out.append(EditCandidate(moment_id=str(moment.get("moment_id","moment")),subwindow_id=f"window_{i:03d}",start=round(start,4),end=round(end,4),score=round(score,4))); i+=1; start+=step
    return sorted(out,key=lambda x:(-x.score,x.start))[:top_k]
