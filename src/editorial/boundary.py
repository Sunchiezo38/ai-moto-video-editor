from __future__ import annotations
import math
def boundary_salience(a:dict,b:dict)->dict:
    def v(x,k): return float(x.get(k,0) or 0)
    luma=abs(v(a,"luma")-v(b,"luma")); motion=abs(v(a,"action_score")-v(b,"action_score")); semantic=0.0 if a.get("state")==b.get("state") else 1.0
    ea=a.get("embedding",[]); eb=b.get("embedding",[]); d=.0
    if ea and len(ea)==len(eb):
        na=math.sqrt(sum(x*x for x in ea)); nb=math.sqrt(sum(x*x for x in eb)); d=1-sum(x*y for x,y in zip(ea,eb))/max(1e-9,na*nb)
    score=max(0.,min(1.,.45*d+.25*luma+.2*motion+.1*semantic)); typ="STRUCTURAL" if semantic>.5 else "RHYTHMIC" if score>.25 else "CONTINUITY"
    return {"boundary_type":typ,"score":round(score,4),"dino_distance":round(d,4),"luma_delta":round(luma,4),"motion_delta":round(motion,4),"semantic_change":semantic}
