from __future__ import annotations

import math
from collections import Counter


VEHICLES={"car","truck","bus","motorcycle","bicycle"}


def _centers(frames:list[dict],labels:set[str])->list[list[tuple[float,float,float]]]:
    rows=[]
    for frame in frames:
        local=[]
        for obj in frame.get("objects",[]):
            if not any(x in obj.get("label","") for x in labels) or not obj.get("grounded"):continue
            box=obj.get("bbox_norm")
            if not box:continue
            x1,y1,x2,y2=box;local.append(((x1+x2)/2,(y1+y2)/2,max(0,(x2-x1)*(y2-y1))))
        rows.append(local)
    return rows


def adjudicate_temporal_actions(frames:list[dict],flow:dict,old:dict|None=None)->dict:
    vehicles=_centers(frames,VEHICLES);n=max(1,len(frames));present=sum(bool(x) for x in vehicles);early=[x for row in vehicles[:max(1,n//3)] for x in row];middle=[x for row in vehicles[n//3:max(n//3+1,2*n//3)] for x in row];late=[x for row in vehicles[-max(1,n//3):] for x in row]
    ahead=bool(early) and any(.3<=x[0]<=.7 for x in early);growth=bool(early and middle) and max(x[2] for x in middle)>max(x[2] for x in early)*1.15;lateral=bool(middle) and any(x[0]<.36 or x[0]>.64 for x in middle);exit_side=bool(middle) and (not late or max(x[2] for x in late)<max(x[2] for x in middle)*.7);ego=flow.get("motion_coherence",0)>.12 and flow.get("mean_flow_magnitude",0)>.5
    overtake=sum((ahead,growth,lateral,exit_side,ego))/5 if present>=3 else 0.;left=sum(any(x[0]<.42 for x in row) for row in vehicles);right=sum(any(x[0]>.58 for x in row) for row in vehicles);bilateral_frames=sum(any(x[0]<.42 for x in row) and any(x[0]>.58 for x in row) for row in vehicles);bilateral=left>=3 and right>=3 and bilateral_frames>=3;corridor=sum(not any(.42<=x[0]<=.58 for x in row) for row in vehicles)>=3;lane=(.42*bilateral+.18*corridor+.2*min(1,bilateral_frames/3)+.12*ego+.08*(flow.get("center_flow",0)>.5)) if bilateral and present>=4 else 0.
    yaw=abs(flow.get("yaw_flow",0))/(flow.get("left_flow",0)+flow.get("right_flow",0)+.01);road_support=sum("road" in f.get("scene_tags",[]) for f in frames)/n;corner=max(0,min(1,(yaw-.07)/.24))*(.7+.3*road_support) if road_support>=.35 else 0.;rad=flow.get("radial_expansion",0);accel=max(0,min(1,.5+.18*rad+.08*flow.get("flow_acceleration",0)));brake=max(0,min(1,.5-.18*rad-.08*flow.get("flow_acceleration",0)));stopping=brake*(1-min(1,flow.get("mean_flow_magnitude",0)/3))
    scores={"OVERTAKE_LIKE":overtake,"LANE_SPLIT_LIKE":lane,"CORNER_LIKE":corner,"ACCELERATION_LIKE":accel,"BRAKING_LIKE":brake,"STOPPING_LIKE":stopping};label,confidence=max(scores.items(),key=lambda x:x[1]);
    if confidence<.68:label="GENERIC_ROAD_ACTION" if ego and road_support>.3 else "NO_CLEAR_ACTION"
    evidence=[x for x,v in (("vehicle_ahead",ahead),("relative_size_growth",growth),("lateral_pass",lateral),("vehicle_exit",exit_side),("coherent_ego_flow",ego),("bilateral_vehicle_support",bilateral),("persistent_road_semantics",road_support>=.5)) if v]
    sources=["florence_grounding","multi_frame_consistency","farneback_flow"]
    if old:sources.append("v2_1_weak_prior")
    return {"label":label,"confidence":round(float(confidence),4),"scores":{k:round(float(v),4) for k,v in scores.items()},"evidence":evidence,"semantic_evidence_sources":sources,"observed_vehicle_frames":present,"road_support":round(road_support,4),"caption_is_not_truth":True}


def classify_human(frames:list[dict],speech:bool)->dict:
    people=sum(any("person" in o.get("label","") and o.get("grounded") for o in f.get("objects",[])) for f in frames);tags=Counter(t for f in frames for t in f.get("scene_tags",[]));visual=people>=3;indoor=tags["indoor"]>=2 or tags["store"]>=2;bag=sum(any(any(k in o.get("label","") for k in ("bag","package")) for o in f.get("objects",[])) for f in frames)>=2
    if visual and indoor and bag:label="PICKUP_LIKE"
    elif visual and indoor:label="HUMAN_INTERACTION"
    elif indoor:label="INDOOR_STOP"
    elif speech:label="WAITING"
    else:label="NO_CLEAR_HUMAN_EVENT"
    confidence=.78 if visual and indoor else .65 if indoor else .42 if speech else .2
    return {"label":label,"confidence":confidence,"person_frames":people,"speech_support":speech,"speech_alone_not_handoff":True}


def scenic_score(frames:list[dict],framing:float,novelty:float)->dict:
    tags=Counter(t for f in frames for t in f.get("scene_tags",[]));vista=(tags["landscape"]+tags["mountain"]+tags["city"]+tags["building"]+tags["sky"])/max(1,len(frames));generic=tags["road"]>=len(frames)*.6 and vista<.35;score=max(0,min(1,.42*vista+.25*framing+.2*novelty+.13*(not generic)))
    return {"confidence":round(score,4),"generic_clean_road":generic,"evidence_tags":dict(tags)}


def semantic_bad_angle(road_ahead:float,bike_ground:float,occlusion:float)->float:
    return round(max(0,min(1,.5*bike_ground+.35*occlusion+.3*(1-road_ahead))),4)


def short_hook_score(action:float,novelty:float,framing:float,rarity:float,complete:float,first_interest:float,duplicate_penalty:float,label:str)->float:
    semantic=action if label not in {"NO_CLEAR_ACTION","GENERIC_ROAD_ACTION"} else action*.25;return round(max(0,min(1,.24*semantic+.17*novelty+.17*framing+.12*rarity+.13*complete+.17*first_interest-.25*duplicate_penalty)),4)
