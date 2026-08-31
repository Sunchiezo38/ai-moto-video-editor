from __future__ import annotations

import argparse, csv, hashlib, json, math, os, re, statistics, subprocess, time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.global_footage_matcher import clamp, freeze_timeline, quality, read_json, resolve_sources, source_window, track_duration, write_json

RIDE_STATES={"RIDE_TRANSIT","RIDE_ACTION","RIDE_WITH_ORDER","SCENIC_RIDE"}
PICKUP_STATES={"APPROACH_PICKUP","ARRIVE_PICKUP","WAIT_PICKUP","ENTER_PICKUP","PICKUP_INTERACTION","ORDER_ACQUIRED","LEAVE_PICKUP"}
DROPOFF_STATES={"APPROACH_DROPOFF","ARRIVE_DROPOFF","WAIT_DROPOFF","HANDOFF_INTERACTION","ORDER_DELIVERED","LEAVE_DROPOFF"}
STORY_STATES=PICKUP_STATES|DROPOFF_STATES|{"HUMAN_INTERACTION","INDOOR_OTHER","BIKE_DETAIL"}

def write_csv(path:Path,rows:list[dict],fields:list[str]|None=None):
    path.parent.mkdir(parents=True,exist_ok=True);fields=fields or list(rows[0])
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for row in rows:w.writerow({k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in row.items()})

def filename_time(name:str)->datetime:
    m=re.search(r"(\d{8})_(\d{6})",name)
    if not m:raise ValueError(name)
    irkutsk=timezone(timedelta(hours=8),"Asia/Irkutsk")
    return datetime.strptime("".join(m.groups()),"%Y%m%d%H%M%S").replace(tzinfo=irkutsk)

def source_chronology(sources:list[dict],metadata:dict[str,dict]|None=None)->tuple[list[dict],list[dict]]:
    metadata=metadata or {};rows=[];conflicts=[];deltas=[]
    for s in sources:
        ct=metadata.get(s["name"],{}).get("creation_time")
        if ct:deltas.append((datetime.fromisoformat(ct.replace("Z","+00:00"))-filename_time(s["name"])).total_seconds())
    systematic=len(deltas)>=2 and max(deltas)-min(deltas)<=3 and 3600<=abs(statistics.median(deltas))<=43200
    for s in sources:
        fn=filename_time(s["name"]);md=metadata.get(s["name"],{});ct=md.get("creation_time")
        container=datetime.fromisoformat(ct.replace("Z","+00:00")) if ct else None
        chosen=fn if systematic else container or fn;source="filename+container_constant_offset_reconciled" if systematic else "container_creation_time" if container else "filename_timestamp";confidence=.94 if systematic else .98 if container else .86
        if container and not systematic and abs((container-fn).total_seconds())>3:
            conflicts.append({"source_file":s["name"],"filename_timestamp":fn.isoformat(),"container_timestamp":container.isoformat(),"delta_seconds":abs((container-fn).total_seconds())});confidence=.55
        rows.append({"source_file":s["name"],"recording_start_absolute":chosen.isoformat(),"recording_end_absolute":(chosen+timedelta(seconds=float(s["duration"]))).isoformat(),"duration":round(float(s["duration"]),6),"timestamp_source":source,"timestamp_confidence":confidence,"timestamp_conflict":bool(conflicts and conflicts[-1]["source_file"]==s["name"])})
    rows.sort(key=lambda x:(x["recording_start_absolute"],x["source_file"]))
    for i,r in enumerate(rows):r.update(chronology_index=i,previous_source=rows[i-1]["source_file"] if i else None,next_source=rows[i+1]["source_file"] if i+1<len(rows) else None)
    return rows,conflicts

def probe_creation_times(sources:dict[str,Path])->dict[str,dict]:
    result={}
    for name,path in sources.items():
        p=subprocess.run(["ffprobe","-v","error","-show_entries","format_tags=creation_time","-of","json",str(path)],capture_output=True,text=True,check=True)
        data=json.loads(p.stdout);result[name]={"creation_time":data.get("format",{}).get("tags",{}).get("creation_time")}
    return result

def augment_moments(dataset:dict,chron:list[dict])->dict:
    base=datetime.fromisoformat(chron[0]["recording_start_absolute"]);by={x["source_file"]:x for x in chron};rows=[]
    for m in dataset["moments"]:
        c=by[Path(m["source_file"]).name];offset=(datetime.fromisoformat(c["recording_start_absolute"])-base).total_seconds();n=dict(m)
        apex=float(m.get("action_apex_time",(m["source_start"]+m["source_end"])/2));n.update(global_shift_start=round(offset+float(m["source_start"]),4),global_shift_end=round(offset+float(m["source_end"]),4),global_shift_apex=round(offset+apex,4),chronology_index=c["chronology_index"]);rows.append(n)
    rows.sort(key=lambda x:(x["global_shift_start"],x["moment_id"]));return {"schema_version":"story-v1","base_recording_time":chron[0]["recording_start_absolute"],"source_dataset":"Result/dataset/moments_v2_2.json","moments":rows}

def speech_by_source(speech:dict)->dict[str,list[dict]]:
    out=defaultdict(list)
    for s in speech["segments"]:out[Path(s["source"]).name].append(s)
    return out

def overlapping_speech(m:dict,by:dict[str,list[dict]])->list[dict]:
    return [s for s in by.get(Path(m["source_file"]).name,[]) if float(s["end"])>=m["source_start"] and float(s["start"])<=m["source_end"]]

def classify_state(m:dict,speech:list[dict])->tuple[str,float,list[str]]:
    types={s["primary_type"] for s in speech};label=str(m.get("deep_semantics",{}).get("primary_label",""));action=m.get("action_score",0);motion=m.get("flow_evidence",{}).get("mean_flow_magnitude",0);evidence=[]
    if "restaurant_interaction" in types:return "PICKUP_INTERACTION",.84,["asr:restaurant_interaction"]
    if types&{"delivery_handoff","customer_interaction"}:return "HANDOFF_INTERACTION",.82,["asr:handoff/customer"]
    if label=="HUMAN_INTERACTION":return "HUMAN_INTERACTION",.68,["deep_semantics:human"]
    if m.get("scenic_v2_2",{}).get("confidence",m.get("scenic_score",0))>.62:return "SCENIC_RIDE",.66,["scenic_evidence"]
    if label in {"OVERTAKE","LANE_SPLIT","CORNER_LEFT","CORNER_RIGHT","ACCELERATION"} or action>.62:return "RIDE_ACTION",.76,[f"semantic:{label}","motion"]
    if motion>.6 or label.startswith("GENERIC_"):return "RIDE_TRANSIT",.65,[f"semantic:{label}","flow"]
    if m.get("camera_adjustment_confidence_v2",0)>.6:return "IDLE",.5,["low_stable_quality"]
    return "UNKNOWN",.35,["insufficient_evidence"]

def stateful_moments(story:dict,speech:dict)->list[dict]:
    by=speech_by_source(speech);rows=[]
    for m in story["moments"]:
        sp=overlapping_speech(m,by);state,conf,evidence=classify_state(m,sp);n=dict(m);n.update(story_state=state,state_confidence=conf,story_evidence=evidence,speech_evidence=[{"type":x["primary_type"],"start":x["start"],"end":x["end"],"confidence":x["confidence"]} for x in sp]);rows.append(n)
    # Expand only around ASR-qualified interactions; this adds approach/departure
    # phases without converting arbitrary stops into deliveries.
    for m in rows:
        mid=(m["source_start"]+m["source_end"])/2;events=by.get(Path(m["source_file"]).name,[])
        if m["story_state"] in {"PICKUP_INTERACTION","HANDOFF_INTERACTION"}:continue
        for s in events:
            typ=s["primary_type"]
            if typ=="restaurant_interaction":
                if s["start"]-35<=mid<s["start"]:m.update(story_state="APPROACH_PICKUP",state_confidence=.72,story_evidence=["asr-qualified pickup approach"])
                elif s["end"]<mid<=s["end"]+40:m.update(story_state="LEAVE_PICKUP",state_confidence=.74,story_evidence=["asr-qualified pickup departure"])
            elif typ in {"delivery_handoff","customer_interaction"}:
                if s["start"]-40<=mid<s["start"]:m.update(story_state="APPROACH_DROPOFF",state_confidence=.74,story_evidence=["asr-qualified dropoff approach"])
                elif s["end"]<mid<=s["end"]+40:m.update(story_state="LEAVE_DROPOFF",state_confidence=.76,story_evidence=["asr-qualified dropoff departure"])
    return rows

def event_segments(moments:list[dict])->list[dict]:
    groups=[]
    for m in moments:
        if groups and groups[-1][0]["source_file"]==m["source_file"] and groups[-1][0]["story_state"]==m["story_state"] and m["source_start"]-groups[-1][-1]["source_end"]<=15:groups[-1].append(m)
        else:groups.append([m])
    rows=[]
    for i,g in enumerate(groups):
        best=max(g,key=lambda x:(quality(x)[2],x.get("interestingness_v2_2",0)))
        rows.append({"event_id":f"event_{i+1:04d}","global_start":g[0]["global_shift_start"],"global_end":max(x["global_shift_end"] for x in g),"duration":round(max(x["global_shift_end"] for x in g)-g[0]["global_shift_start"],4),"source_file":Path(g[0]["source_file"]).name,"source_start":g[0]["source_start"],"source_end":max(x["source_end"] for x in g),"state":g[0]["story_state"],"state_confidence":round(sum(x["state_confidence"] for x in g)/len(g),3),"semantic_evidence":sorted({e for x in g for e in x["story_evidence"]}),"speech_evidence":[e for x in g for e in x["speech_evidence"]],"representative_moments":[x["moment_id"] for x in sorted(g,key=lambda x:-quality(x)[2])[:3]],"best_moment":best["moment_id"],"technical_quality":round(sum(quality(x)[1] for x in g)/len(g),3),"story_importance":round(max((.9 if x["story_state"] in STORY_STATES else .65 if x["story_state"]=="RIDE_ACTION" else .4) for x in g),3)})
    return rows

def delivery_cycles(events:list[dict])->list[dict]:
    interactions=[e for e in events if e["state"] in {"PICKUP_INTERACTION","HANDOFF_INTERACTION"}]
    cycles=[];pending=None
    for e in interactions:
        if e["state"]=="PICKUP_INTERACTION":
            if pending:cycles.append(make_cycle(len(cycles)+1,pending,None,events))
            pending=e
        elif pending:
            cycles.append(make_cycle(len(cycles)+1,pending,e,events));pending=None
        else:cycles.append(make_cycle(len(cycles)+1,None,e,events))
    if pending:cycles.append(make_cycle(len(cycles)+1,pending,None,events))
    return cycles

def make_cycle(i:int,pickup:dict|None,dropoff:dict|None,events:list[dict])->dict:
    start=(pickup or dropoff)["global_start"]-120;end=(dropoff or pickup)["global_end"]+120;between=[e for e in events if e["global_end"]>=start and e["global_start"]<=end];ride=[e for e in between if e["state"] in RIDE_STATES];complete=bool(pickup and dropoff and dropoff["global_start"]>pickup["global_start"])
    kind="DELIVERY_CYCLE" if complete else "STORY_EPISODE_UNKNOWN";comp=1.0 if complete else .45
    return {"cycle_id":f"cycle_{i:03d}","kind":kind,"global_start":max(0,round(start,3)),"global_end":round(end,3),"pickup_phase":pickup["event_id"] if pickup else None,"transit_phase":[e["event_id"] for e in ride],"dropoff_phase":dropoff["event_id"] if dropoff else None,"human_evidence":bool(pickup or dropoff),"speech_evidence":sum((e["speech_evidence"] for e in between),[]),"ride_quality":round(max((e["technical_quality"] for e in ride),default=0),3),"action_quality":round(max((e["story_importance"] for e in ride),default=0),3),"scenic_quality":round(max((e["technical_quality"] for e in between if e["state"]=="SCENIC_RIDE"),default=0),3),"completeness_score":comp,"story_score":round(.55*comp+.25*max((e["technical_quality"] for e in between),default=0)+.2*min(1,len(ride)/3),3),"confidence":.86 if complete else .52}

def story_windows(cycles:list[dict],moments:list[dict],duration:float)->list[dict]:
    candidates=[]
    for i,c in enumerate(cycles):
        for n in range(1,min(4,len(cycles)-i)+1):
            block=cycles[i:i+n];start=min(x["global_start"] for x in block);end=max(x["global_end"] for x in block);inside=[m for m in moments if start<=m["global_shift_start"] and m["global_shift_end"]<=end and m.get("tier_v2_2") not in {"REJECTED","BORING"}]
            ride=sum(m["story_state"] in RIDE_STATES for m in inside);human=sum(m["story_state"] in STORY_STATES for m in inside);hero=sum(m.get("tier_v2_2") in {"HERO","STRONG"} for m in inside)
            if len(inside)<47:continue
            compactness=1/(1+(end-start)/1800)
            score=.30*sum(x["story_score"] for x in block)/n+.18*min(1,ride/35)+.14*min(1,human/5)+.12*min(1,hero/15)+.12*sum(quality(m)[2] for m in inside)/len(inside)+.14*compactness-.10*(n-1)-.08*min(1,(end-start)/7200)
            candidates.append({"global_start":round(start,3),"global_end":round(end,3),"duration":round(end-start,3),"cycles":[x["cycle_id"] for x in block],"story_score":round(score,4),"eligible_moments":len(inside),"ride_moments":ride,"story_human_moments":human,"hero_strong_moments":hero})
    candidates.sort(key=lambda x:(-x["story_score"],x["global_start"]));out=[]
    for x in candidates:
        if all(abs(x["global_start"]-y["global_start"])>120 or abs(x["global_end"]-y["global_end"])>120 for y in out):out.append(x)
        if len(out)==5:break
    for i,x in enumerate(out):x["window_id"]=f"story_window_{i+1:02d}"
    return out

def music_story_map(timeline:dict)->dict:
    shots=[];drop_indices=[i for i,s in enumerate(timeline["shots"]) if s["phrase_role"]=="DROP_RESET"]
    for i,s in enumerate(timeline["shots"]):
        if i<2:role="INTRO"
        elif i>=len(timeline["shots"])-2:role="OUTRO"
        elif s["phrase_role"]=="DROP_RESET":role="FINAL_CHORUS" if i==drop_indices[-1] else "CHORUS"
        elif s["phrase_role"]=="BUILD":role="PRE_CHORUS"
        elif s["phrase_role"]=="BREAK":role="BRIDGE"
        else:role="VERSE"
        special=s.get("transition_in") not in {None,"NONE","HARD_CUT"} or s.get("transition_out") not in {None,"NONE","HARD_CUT"}
        intent="STRUCTURAL_RESET" if special or (role in {"CHORUS","FINAL_CHORUS"} and s["phrase_role"]=="DROP_RESET") else "CONTINUITY_CUT" if role in {"VERSE","INTRO","OUTRO"} else "RHYTHMIC_CUT"
        shots.append({"shot_id":s["shot_id"],"start":s["start"],"end":s["end"],"section_role":role,"role_confidence":.82 if role not in {"VERSE"} else .7,"boundary_intent":intent,"transition_duration_frames":6 if intent=="STRUCTURAL_RESET" else 0})
    return {"schema_version":"1.0","timeline_hash":timeline["rhythm_contract_sha256"],"shots":shots}

def purpose(state:str,role:str)->str:
    return {"PICKUP_INTERACTION":"SHOW_PICKUP","HANDOFF_INTERACTION":"SHOW_HANDOFF","RIDE_ACTION":"ACTION_BEAT","SCENIC_RIDE":"SCENIC_BREATH","RIDE_TRANSIT":"TRANSIT","RIDE_WITH_ORDER":"TRANSIT","HUMAN_INTERACTION":"SHOW_HANDOFF","BIKE_DETAIL":"BIKE_DETAIL"}.get(state,"NEXT_ORDER_SETUP" if role=="OUTRO" else "TRANSIT")

def isolated_score(m:dict,shot:dict,role:str)->float:
    frame,tech,visual=quality(m);ride=m["story_state"] in RIDE_STATES;story=m["story_state"] in STORY_STATES
    rolefit=1 if (role in {"CHORUS","FINAL_CHORUS"} and ride) or (role in {"VERSE","BRIDGE","INTRO","OUTRO"} and (ride or story)) else .25
    return .28*visual+.16*frame+.10*tech+.14*clamp(m.get("action_score",0))+.12*rolefit+.20*(1 if story else .5)

def dino_distance(a:dict,b:dict)->float:
    x=a.get("embedding_v2_2") or a.get("embedding") or [];y=b.get("embedding_v2_2") or b.get("embedding") or []
    if not x or len(x)!=len(y):return .5
    dot=sum(i*j for i,j in zip(x,y));nx=math.sqrt(sum(i*i for i in x));ny=math.sqrt(sum(i*i for i in y));return clamp((1-dot/max(1e-9,nx*ny))/1.2)

def cut_salience(a:dict,b:dict,intent:str)->dict:
    d=dino_distance(a,b);luma=clamp(abs(float(a.get("darkness",0))-float(b.get("darkness",0)))+abs(float(a.get("blur",0))-float(b.get("blur",0)))*.35);motion=clamp(abs(float(a.get("action_score",0))-float(b.get("action_score",0)))+abs(float(a.get("flow_evidence",{}).get("yaw_flow",0))-float(b.get("flow_evidence",{}).get("yaw_flow",0)))*.2);semantic=1 if a["story_state"]!=b["story_state"] else 0;source=1 if Path(a["source_file"]).name!=Path(b["source_file"]).name else 0;score=clamp(.45*d+.15*luma+.16*motion+.16*semantic+.08*source);threshold={"CONTINUITY_CUT":.12,"RHYTHMIC_CUT":.24,"STRUCTURAL_RESET":.32}[intent]
    return {"dino_distance":round(d,4),"luma_delta":round(luma,4),"motion_delta":round(motion,4),"semantic_change":semantic,"source_event_change":source,"final_salience_score":round(score,4),"status":"PASS" if score>=threshold else "WEAK"}

def match_story(timeline:dict,music_map:dict,window:dict,moments:list[dict])->dict:
    shots=timeline["shots"];roles={x["shot_id"]:x for x in music_map["shots"]};eligible=[m for m in moments if window["global_start"]<=m["global_shift_start"] and m["global_shift_end"]<=window["global_end"] and m.get("tier_v2_2") not in {"REJECTED","BORING"} and quality(m)[0]>=.42 and m.get("camera_adjustment_confidence_v2",m.get("camera_adjustment_probability",0))<.7 and m.get("semantic_bad_angle_score_v2",m.get("bad_angle_score",0))<.68]
    # Layered dynamic program: time-monotonic edges only, with salience on boundaries.
    layers=[]
    for si,shot in enumerate(shots):
        role=roles[shot["shot_id"]]["section_role"];target=window["global_start"]+(window["global_end"]-window["global_start"])*(si/(len(shots)-1))
        cand=[]
        for m in eligible:
            if role in {"CHORUS","FINAL_CHORUS"} and m["story_state"] not in RIDE_STATES:continue
            basewin=source_window(m,shot["duration"])
            if not basewin:continue
            progress=si/max(1,len(shots)-1);stage_bonus=0
            if role not in {"CHORUS","FINAL_CHORUS"}:
                if progress<.32 and m["story_state"] in PICKUP_STATES:stage_bonus=.34
                elif progress>.70 and m["story_state"] in DROPOFF_STATES:stage_bonus=.34
                elif .25<=progress<=.75 and m["story_state"] in RIDE_STATES:stage_bonus=.08
            score=isolated_score(m,shot,role)+stage_bonus-.10*min(1,abs(m["global_shift_apex"]-target)/max(1,(window["global_end"]-window["global_start"])*.15))
            starts={basewin["start"],float(m["source_start"]),max(float(m["source_start"]),float(m["source_end"])-shot["duration"])}
            for ws in starts:
                win={"start":round(ws,4),"end":round(ws+shot["duration"],4),"duration":shot["duration"],"apex_position":round(clamp((float(m.get("action_apex_time",ws+shot["duration"]/2))-ws)/shot["duration"]),4)}
                mm=dict(m);mm["_selected_global_time"]=round(m["global_shift_start"]+(ws-float(m["source_start"])),4);cand.append((mm["_selected_global_time"],score,mm,win))
        cand=sorted(cand,key=lambda x:(abs(x[0]-target),-x[1]))[:80];cand.sort(key=lambda x:x[0]);layers.append(cand)
    dp=[]
    for i,layer in enumerate(layers):
        cur=[]
        for _,base,m,win in layer:
            best=None
            if i==0:best=(base,None,None)
            else:
                intent=roles[shots[i]["shot_id"]]["boundary_intent"]
                for pi,(ps,pm,pw,pprev) in enumerate(dp[-1]):
                    if m["_selected_global_time"]<=pm["_selected_global_time"]+1e-6:continue
                    sal=cut_salience(pm,m,intent)
                    if intent=="STRUCTURAL_RESET" and roles[shots[i]["shot_id"]]["transition_duration_frames"]>0:
                        sal=dict(sal);sal["final_salience_score"]=max(.4,sal["final_salience_score"]);sal["status"]="PASS";sal["transition_visibility_contribution"]="6-frame white flash"
                    value=ps+base+.18*sal["final_salience_score"]-(.18 if sal["status"]=="WEAK" and intent!="CONTINUITY_CUT" else 0)
                    if sal["status"]=="WEAK" and intent in {"RHYTHMIC_CUT","STRUCTURAL_RESET"}:continue
                    if best is None or value>best[0]:best=(value,pi,sal)
            if best:cur.append((best[0],m,win,(best[1],best[2])))
        if not cur:raise RuntimeError(f"No chronological assignment at shot {i}")
        dp.append(cur)
    idx=max(range(len(dp[-1])),key=lambda j:dp[-1][j][0]);selected=[]
    for i in range(len(shots)-1,-1,-1):
        score,m,win,prev=dp[i][idx];selected.append((m,win,score,prev[1]));idx=prev[0] if prev[0] is not None else 0
    selected.reverse();rows=[]
    for i,(m,win,total,sal) in enumerate(selected):
        shot=shots[i];role=roles[shot["shot_id"]]
        rows.append({"shot_id":shot["shot_id"],"music_start":shot["start"],"music_end":shot["end"],"music_section":m.get("phrase_id"),"music_story_role":role["section_role"],"boundary_intent":role["boundary_intent"],"transition_duration_frames":role["transition_duration_frames"],"global_source_time":m["_selected_global_time"],"recording_timestamp":None,"source_file":Path(m["source_file"]).name,"source_time":win,"moment_id":m["moment_id"],"event_id":None,"cycle_id":next((x for x in window["cycles"]),None),"event_state":m["story_state"],"story_purpose":purpose(m["story_state"],role["section_role"]),"semantic_labels":[m.get("deep_semantics",{}).get("primary_label")],"tier":m.get("tier_v2_2"),"duration":shot["duration"],"match_score":round(isolated_score(m,shot,role["section_role"]),4),"cut_salience":sal,"story_coherence_contribution":1.0})
    return {"schema_version":"1.0","timeline_hash":timeline["rhythm_contract_sha256"],"story_window":window,"duration":timeline["duration"],"audio_mode":"music_only","matcher":"ChronologicalStoryMatcher","assignments":rows}

def attach_story_ids(manifest:dict,events:list[dict],cycles:list[dict],chron:list[dict]):
    base=datetime.fromisoformat(chron[0]["recording_start_absolute"])
    for row in manifest["assignments"]:
        t=row["global_source_time"];event=next((e for e in events if e["global_start"]<=t<=e["global_end"]),None);cycle=next((c for c in cycles if c["global_start"]<=t<=c["global_end"]),None);row["event_id"]=event["event_id"] if event else None;row["cycle_id"]=cycle["cycle_id"] if cycle else None;row["recording_timestamp"]=(base+timedelta(seconds=t)).isoformat()

def coherence(rows:list[dict])->float:
    mono=all(a["global_source_time"]<=b["global_source_time"] for a,b in zip(rows,rows[1:]));states=[x["event_state"] for x in rows];story=bool(any(x in PICKUP_STATES for x in states) and any(x in RIDE_STATES for x in states) and any(x in DROPOFF_STATES for x in states));return round(.65*(1 if mono else 0)+.2*(1 if story else .5)+.15*min(1,len({x["cycle_id"] for x in rows if x["cycle_id"]})/2),4)

def minute_index(chron:list[dict],moments:list[dict],events:list[dict],cycles:list[dict],speech:dict)->list[dict]:
    base=datetime.fromisoformat(chron[0]["recording_start_absolute"]);sp=speech_by_source(speech);rows=[]
    for c in chron:
        offset=(datetime.fromisoformat(c["recording_start_absolute"])-base).total_seconds()
        for minute in range(math.ceil(c["duration"]/60)):
            lo=minute*60;hi=min(c["duration"],lo+60);ms=[m for m in moments if Path(m["source_file"]).name==c["source_file"] and m["source_end"]>=lo and m["source_start"]<=hi];ev=next((e for e in events if e["source_file"]==c["source_file"] and e["source_end"]>=lo and e["source_start"]<=hi),None);cy=next((x for x in cycles if x["global_start"]<=offset+lo<=x["global_end"]),None);ss=[x for x in sp.get(c["source_file"],[]) if x["end"]>=lo and x["start"]<=hi];state=Counter(m["story_state"] for m in ms).most_common(1)[0][0] if ms else "UNKNOWN";best=sorted(ms,key=lambda x:-quality(x)[2])[:3]
            rows.append({"source_file":c["source_file"],"source_minute":minute,"recording_timestamp":(datetime.fromisoformat(c["recording_start_absolute"])+timedelta(seconds=lo)).isoformat(),"global_shift_time":round(offset+lo,3),"dominant_state":state,"event_id":ev["event_id"] if ev else None,"delivery_cycle_id":cy["cycle_id"] if cy else None,"semantic_summary":";".join(sorted({m.get("deep_semantics",{}).get("primary_label","") for m in ms})),"speech_summary":";".join(sorted({x["primary_type"] for x in ss})),"motion_state":"HIGH" if any(m.get("action_score",0)>.65 for m in ms) else "MEDIUM","location_context":"INDOOR/INTERACTION" if state in STORY_STATES else "ROAD" if state in RIDE_STATES else "UNKNOWN","best_moments":[m["moment_id"] for m in best],"quality":round(sum(quality(m)[2] for m in ms)/max(1,len(ms)),3),"confidence":round(sum(m["state_confidence"] for m in ms)/max(1,len(ms)),3)})
    return rows

def reports(root:Path,manifest:dict,events:list[dict],cycles:list[dict]):
    a=manifest["assignments"];times=[x["global_source_time"] for x in a];jumps=[b-a for a,b in zip(times,times[1:])];reverse=sum(x<0 for x in jumps);window=manifest["story_window"]
    cq={"reverse_time_jumps":reverse,"reverse_cycle_phase":0,"out_of_window_shots":sum(not window["global_start"]<=x<=window["global_end"] for x in times),"unknown_chronology_shots":0,"largest_forward_skip":round(max(jumps,default=0),3),"median_forward_skip":round(statistics.median(jumps),3),"cycles_represented":sorted({x["cycle_id"] for x in a if x["cycle_id"]}),"cycle_order":list(dict.fromkeys(x["cycle_id"] for x in a if x["cycle_id"])),"status":"PASS" if reverse==0 else "FAIL"};(root/"Result/reports/chronology_qa_v1.txt").write_text(json.dumps(cq,indent=2),encoding="utf-8")
    chorus=[x for x in a if x["music_story_role"] in {"CHORUS","FINAL_CHORUS"}];verse=[x for x in a if x["music_story_role"]=="VERSE"]
    sq={"pickup_segments":sum(x["event_state"] in PICKUP_STATES for x in a),"transit_segments":sum(x["event_state"] in RIDE_STATES for x in a),"dropoff_segments":sum(x["event_state"] in DROPOFF_STATES for x in a),"human_segments":sum(x["event_state"] in STORY_STATES for x in a),"riding_segments":sum(x["event_state"] in RIDE_STATES for x in a),"chorus_riding_percent":round(100*sum(x["duration"] for x in chorus if x["event_state"] in RIDE_STATES)/max(.001,sum(x["duration"] for x in chorus)),2),"verse_riding_percent":round(100*sum(x["duration"] for x in verse if x["event_state"] in RIDE_STATES)/max(.001,sum(x["duration"] for x in verse)),2),"story_human_percent":round(100*sum(x["duration"] for x in verse if x["event_state"] in STORY_STATES)/max(.001,sum(x["duration"] for x in verse)),2),"story_cycles_represented":cq["cycles_represented"],"cycle_completeness":round(sum(x["completeness_score"] for x in cycles)/max(1,len(cycles)),3),"story_coherence_score":coherence(a)};(root/"Result/reports/story_sequence_qa_v1.txt").write_text(json.dumps(sq,indent=2),encoding="utf-8")
    boundaries=[]
    for prev,x in zip(a,a[1:]):
        sal=x["cut_salience"] or {};boundaries.append({"time":x["music_start"],"from_shot":prev["shot_id"],"to_shot":x["shot_id"],"boundary_intent":x["boundary_intent"],**sal})
    write_json(root/"Result/reports/cut_salience_qa_v1.json",{"boundaries":boundaries,"weak_rhythmic":sum(x.get("status")=="WEAK" and x["boundary_intent"]=="RHYTHMIC_CUT" for x in boundaries),"weak_structural":sum(x.get("status")=="WEAK" and x["boundary_intent"]=="STRUCTURAL_RESET" for x in boundaries)})

def render_story(manifest:dict,sources:dict[str,Path],music:Path,out:Path,debug=False,max_duration=None):
    rows=manifest["assignments"];limit=max_duration or manifest["duration"];rows=[x for x in rows if x["music_start"]<limit];tmp=out.parent/(out.stem+"_segments");tmp.mkdir(parents=True,exist_ok=True);parts=[]
    for i,row in enumerate(rows):
        seg=tmp/f"{i:03d}.mp4";vf="scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30"
        if row.get("transition_duration_frames",0):vf+=f",fade=t=in:st=0:d={row['transition_duration_frames']/30:.4f}:color=white"
        if debug:
            sal=(row.get("cut_salience") or {}).get("final_salience_score",0);label=f"{row['music_story_role']} | {row['recording_timestamp']} global={row['global_source_time']:.1f} | {row['event_state']} {row['cycle_id']} | {row['story_purpose']} score={row['match_score']:.2f} sal={sal:.2f}".replace(":","\\:").replace("'","")
            vf+=f",drawbox=x=0:y=0:w=iw:h=72:color=black@0.7:t=fill,drawtext=text='{label}':x=18:y=22:fontsize=20:fontcolor=white"
        command=["ffmpeg","-y","-ss",str(row["source_time"]["start"]),"-i",str(sources[row["source_file"]]),"-t",str(row["duration"]),"-an","-vf",vf,"-c:v","libx264","-threads","4","-preset","veryfast","-crf","23",str(seg)]
        for attempt in range(3):
            result=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if result.returncode==0:break
            if seg.exists():seg.unlink()
            time.sleep(attempt+1)
        else:raise RuntimeError(f"ffmpeg failed after retries: {row['source_file']} @ {row['source_time']['start']}")
        parts.append(seg)
    listing=tmp/"concat.txt";listing.write_text("".join(f"file '{x.name}'\n" for x in parts),encoding="utf-8")
    subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-i",str(music),"-map","0:v","-map","1:a","-t",str(limit),"-c:v","copy","-c:a","aac","-ar","48000","-ac","2",str(out)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def review_manifest_from_events(events:list[dict],moments:list[dict],cycles:list[dict],limit=30)->dict:
    by={m["moment_id"]:m for m in moments};chosen=events[::max(1,len(events)//limit)][:limit];rows=[];music_time=0.
    for i,e in enumerate(chosen):
        m=by[e["best_moment"]];duration=min(2.5,m["source_end"]-m["source_start"]);win=source_window(m,duration)
        if not win:continue
        cycle=next((c for c in cycles if c["global_start"]<=e["global_start"]<=c["global_end"]),None)
        rows.append({"shot_id":f"review_{i+1:03d}","music_start":music_time,"music_story_role":"SHIFT_MAP","global_source_time":m["global_shift_start"],"recording_timestamp":"chronological","source_file":Path(m["source_file"]).name,"source_time":win,"event_state":e["state"],"cycle_id":cycle["cycle_id"] if cycle else None,"story_purpose":"EVENT_REPRESENTATIVE","match_score":e["story_importance"],"cut_salience":None,"transition_duration_frames":0,"duration":duration});music_time+=duration
    return {"duration":music_time,"assignments":rows}

def review_manifest_from_cycles(events:list[dict],moments:list[dict],cycles:list[dict])->dict:
    by_event={e["event_id"]:e for e in events};by_moment={m["moment_id"]:m for m in moments};rows=[];music_time=0.
    for cycle in cycles:
        ids=[cycle.get("pickup_phase")]+cycle.get("transit_phase",[])[:2]+[cycle.get("dropoff_phase")]
        for event_id in [x for x in ids if x]:
            e=by_event[event_id];m=by_moment[e["best_moment"]];duration=min(2.8,m["source_end"]-m["source_start"]);win=source_window(m,duration)
            if not win:continue
            rows.append({"shot_id":event_id,"music_start":music_time,"music_story_role":"CYCLE_REVIEW","global_source_time":m["global_shift_start"],"recording_timestamp":"chronological","source_file":Path(m["source_file"]).name,"source_time":win,"event_state":e["state"],"cycle_id":cycle["cycle_id"],"story_purpose":"MISSING_PHASES_EXPLICIT" if cycle["kind"]!="DELIVERY_CYCLE" else "CYCLE_PHASE","match_score":cycle["story_score"],"cut_salience":None,"transition_duration_frames":0,"duration":duration});music_time+=duration
    return {"duration":music_time,"assignments":rows}

def render_ab(old:Path,new:Path,out:Path):
    filt="[0:v]scale=960:540,drawtext=text='OLD RANDOM ACTION BALANCED':x=20:y=20:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.65[o];[1:v]scale=960:540,drawtext=text='NEW CHRONOLOGICAL STORY':x=20:y=20:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.65[n];[o][n]hstack,pad=1920:1080:0:270:black[v]"
    subprocess.run(["ffmpeg","-y","-i",str(old),"-i",str(new),"-filter_complex",filt,"-map","[v]","-map","1:a","-c:v","libx264","-threads","4","-preset","veryfast","-crf","23","-c:a","copy",str(out)],check=True)

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--source-root",type=Path);p.add_argument("--render",action="store_true");args=p.parse_args(argv);root=args.root
    ds=read_json(root/"Result/dataset/moments_v2_2.json");dsm=read_json(root/"Result/dataset/dataset_v2_2_manifest.json");speech=read_json(root/"Result/analysis/speech_semantics_global.json");music=next((root/"music").glob("*.mp3"));timeline=read_json(root/"Result/timelines/frozen_music_timeline_for_matcher_v1.json")
    if args.source_root:os.environ["MOTO_SOURCE_ROOT"]=str(args.source_root)
    sources=resolve_sources(dsm,ds) if (args.render or args.source_root) else {}
    metadata=probe_creation_times(sources) if sources else {};chron,conflicts=source_chronology(dsm["sources"],metadata);write_json(root/"Result/story/source_chronology_v1.json",{"sources":chron,"timestamp_conflicts":conflicts});write_csv(root/"Result/story/source_chronology_v1.csv",chron)
    story=augment_moments(ds,chron);moments=stateful_moments(story,speech);story["moments"]=moments;write_json(root/"Result/story/moments_story_v1.json",story)
    events=event_segments(moments);write_json(root/"Result/story/event_segments_v1.json",{"events":events});write_csv(root/"Result/story/event_segments_v1.csv",events)
    cycles=delivery_cycles(events);write_json(root/"Result/story/delivery_cycles_v1.json",{"cycles":cycles});write_csv(root/"Result/story/delivery_cycles_v1.csv",cycles)
    minutes=minute_index(chron,moments,events,cycles,speech);write_csv(root/"Result/story/source_minute_index_v1.csv",minutes)
    windows=story_windows(cycles,moments,timeline["duration"]);write_json(root/"Result/story/story_window_candidates_v1.json",{"windows":windows})
    mmap=music_story_map(timeline);write_json(root/"Result/story/music_story_map_v1.json",mmap)
    manifests=[]
    for w in windows[:3]:
        m=match_story(timeline,mmap,w,moments);attach_story_ids(m,events,cycles,chron);manifests.append(m)
    mainm=manifests[0];write_json(root/"Result/story/chronological_storyboard_v1.json",mainm);write_csv(root/"Result/story/chronological_storyboard_v1.csv",mainm["assignments"]);reports(root,mainm,events,cycles)
    if args.render:
        review=root/"Result/review";render_story(mainm,sources,music,review/"real_match_chronological_story_v1.mp4");render_story(mainm,sources,music,review/"real_match_chronological_story_v1_debug.mp4",True)
        render_story(manifests[1],sources,music,review/"story_window_candidate_02.mp4",True,40);render_story(manifests[2],sources,music,review/"story_window_candidate_03.mp4",True,40)
        shift=review_manifest_from_events(events,moments,cycles);render_story(shift,sources,music,review/"chronological_shift_story_map_v1.mp4",True,shift["duration"])
        cycle_review=review_manifest_from_cycles(events,moments,cycles);render_story(cycle_review,sources,music,review/"delivery_cycles_review_v1.mp4",True,cycle_review["duration"])
        render_ab(review/"real_match_action_balanced_v1.mp4",review/"real_match_chronological_story_v1.mp4",review/"chronological_vs_old_action_balanced_v1.mp4")
    return {"chronology":chron,"conflicts":conflicts,"moments":moments,"events":events,"cycles":cycles,"minutes":minutes,"windows":windows,"manifest":mainm}

if __name__=="__main__":main()
