"""Geometry-first multi-object 16:9 to 9:16 crop planner."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class FrameCompositionTarget:
    regions: list[tuple[float,float,float,float]]
    weights: list[float]
    required: list[bool]
    velocity_x: float=0.

@dataclass(frozen=True)
class SmartCrop:
    center_x: float; center_y: float; scale: float; mode: str; confidence: float; coverage: float; feasible: bool

class SmartVerticalReframerV2:
    aspect=9/16
    def plan(self,target:FrameCompositionTarget,previous:SmartCrop|None=None)->SmartCrop:
        required=[r for r,ok in zip(target.regions,target.required) if ok] or target.regions
        if not required:return SmartCrop(.5,.5,1.,"CENTER_FALLBACK",0.,0.,False)
        x0=min(r[0] for r in required);y0=min(r[1] for r in required);x1=max(r[2] for r in required);y1=max(r[3] for r in required)
        # Vertical crop is full-height at scale=1; zoom out is impossible past source bounds.
        width=max(self.aspect,(x1-x0)*1.12); feasible=width<=1.; width=min(1.,width)
        cx=max(width/2,min(1-width/2,(x0+x1)/2+target.velocity_x*.12)); cy=max(.5,min(.5,(y0+y1)/2))
        if previous and abs(cx-previous.center_x)<.025:cx=previous.center_x # deadband
        coverage=1. if feasible else max(0.,1-(x1-x0-width))
        mode="TRACKED_MULTI_OBJECT" if len(required)>1 else "TRACKED_SINGLE_OBJECT"
        return SmartCrop(cx,cy,1.,mode,.85 if feasible else .2,coverage,feasible)
