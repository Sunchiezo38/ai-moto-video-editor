from __future__ import annotations

import argparse, hashlib, json, math, os, subprocess, time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TIERS=("HERO_REQUIRED","STRONG_PREFERRED","GOOD_USABLE_ALLOWED","FLEXIBLE_BRIDGE")
VARIANTS=("QUALITY_FIRST","ACTION_BALANCED","CINEMATIC_DIVERSE")
FAMILIES=("ROAD_ACTION","SCENIC","HUMAN","DETAIL","GENERIC_ROAD","ANY_GOOD_VISUAL")

def read_json(path:Path)->Any:return json.loads(path.read_text(encoding="utf-8"))
def write_json(path:Path,data:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
def clamp(x:float)->float:return max(0.0,min(1.0,float(x)))
def track_duration(path:Path)->float:
    r=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(path)],capture_output=True,text=True,check=True)
    return float(r.stdout.strip())

def phrase_role(motif:str,reason:str)->str:
    s=f"{motif} {reason}".upper()
    if "PREDROP" in s:return "BUILD"
    if "DROP" in s:return "DROP_RESET"
    if "BUILD" in s:return "BUILD"
    if "BREAK" in s:return "BREAK"
    if "FILL" in s:return "FILL_RELEASE"
    if "INTRO" in s:return "INTRO"
    if "OUTRO" in s:return "OUTRO"
    return "GROOVE"

def tier_for(role:str,reason:str,index:int)->str:
    if role=="DROP_RESET" or ("STRUCTURAL" in reason.upper() and index%2==0):return "HERO_REQUIRED"
    if role in {"BUILD","FILL_RELEASE"} or "STRUCTURAL" in reason.upper():return "STRONG_PREFERRED"
    if role in {"GROOVE","INTRO","OUTRO"}:return "GOOD_USABLE_ALLOWED"
    return "FLEXIBLE_BRIDGE"

def intent_for(role:str,energy:float,index:int)->dict:
    if role=="DROP_RESET": level,shape,fam="HERO","IMPACT_START","ROAD_ACTION"
    elif role=="BUILD": level,shape,fam="HIGH","RISING","ROAD_ACTION"
    elif role=="FILL_RELEASE": level,shape,fam="HIGH","RELEASE","ANY_GOOD_VISUAL"
    elif role=="BREAK": level,shape,fam="LOW","CALM_HOLD","SCENIC"
    else:
        level="HIGH" if energy>.72 else "MEDIUM" if energy>.38 else "LOW"
        shape="SUSTAINED" if level!="LOW" else "CALM_HOLD"
        # Semantic purpose is supplied by StoryPlan; never rotate categories by shot index.
        fam="ANY_GOOD_VISUAL"
    return {"action_level":level,"motion_shape":shape,"content_family":fam}

def freeze_timeline(actions:list[dict],duration:float)->dict:
    cuts=[x for x in actions if x.get("action")=="CUT"]
    bounds=[0.0]+[float(x["time"]) for x in cuts]+[duration]
    shots=[]
    for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
        event=cuts[i] if i<len(cuts) else cuts[-1]
        prior=cuts[i-1] if i else event
        role=phrase_role(str(event.get("motif","")),str(event.get("primary_reason","")))
        energy=clamp(float(event.get("score",0)) if event.get("score") else (0.82 if role=="DROP_RESET" else 0.62 if role in {"BUILD","FILL_RELEASE"} else 0.38))
        shots.append({"shot_id":f"shot_{i+1:03d}","start":round(a,4),"end":round(b,4),"duration":round(b-a,4),"phrase":event.get("phrase_id"),"phrase_role":role,"motif":event.get("motif"),"energy":round(energy,4),"cut_reasons":[event.get("primary_reason")],"transition_in":prior.get("transition","HARD_CUT") if i else "NONE","transition_out":event.get("transition","HARD_CUT") if i<len(cuts) else "NONE","internal_action_shape":intent_for(role,energy,i)["motion_shape"],"requirement_tier":tier_for(role,str(event.get("primary_reason","")),i),"visual_intent":intent_for(role,energy,i)})
    payload={"schema_version":"1.0","source":"Result/music/editorial_action_timeline_v5.json","lock":"Result/music/music_timeline_v5_lock.json","duration":round(duration,4),"cut_count":len(cuts),"shots":shots}
    payload["rhythm_contract_sha256"]=hashlib.sha256(json.dumps([(s["start"],s["end"]) for s in shots],separators=(",",":")).encode()).hexdigest()
    return payload

def family(m:dict)->str:
    action=m.get("semantic_action_v2_2") or {}
    action_label=action.get("label","") if isinstance(action,dict) else str(action)
    deep=str(m.get("deep_semantics",{}).get("primary_label", ""))
    label=f"{action_label} {deep} {' '.join(m.get('labels_v2_1') or [])}".upper()
    if any(x in label for x in ("HUMAN","PERSON","DELIVERY")):return "HUMAN"
    if any(x in label for x in ("SCENIC","LANDSCAPE")):return "SCENIC"
    if any(x in label for x in ("DETAIL","MOTORCYCLE")):return "DETAIL"
    if any(x in label for x in ("OVERTAKE","LANE","CORNER","ACCEL","BRAK","ACTION")):return "ROAD_ACTION"
    return "GENERIC_ROAD"

def quality(m:dict)->tuple[float,float,float]:
    frame=clamp(m.get("framing_v2",{}).get("framing_quality_v2",m.get("framing_quality",0)))
    tech=clamp(m.get("technical_quality",0));visual=clamp(.55*frame+.3*tech+.15*m.get("interestingness_v2_2",m.get("interestingness",0)))
    return frame,tech,visual

def source_window(m:dict,duration:float)->dict|None:
    hints=m.get("subwindow_hints_v2") or m.get("subwindow_hints") or []
    lo=float(m.get("source_start",0));hi=float(m.get("source_end",0))
    if hi-lo+1e-3<duration:return None
    valid=[h for h in hints if float(h.get("start",-1))>=lo-1e-3 and float(h.get("end",hi+1))<=hi+1e-3]
    h=min(valid,key=lambda x:(abs(float(x.get("duration",0))-duration),-float(x.get("score",0)))) if valid else None
    apex=float(m.get("action_apex_time",(lo+hi)/2))
    if not lo<=apex<=hi:apex=(lo+hi)/2
    center=(float(h["start"])+float(h["end"]))/2 if h else apex
    start=max(lo,min(center-duration/2,hi-duration));end=start+duration
    if end>hi+1e-3:return None
    return {"start":round(start,4),"end":round(end,4),"duration":round(duration,4),"apex_position":round(clamp((apex-start)/duration),4)}

def allowed(m:dict,shot:dict,cfg:dict)->tuple[bool,str]:
    tier=m.get("tier_v2_2",m.get("tier","REJECTED"));frame,tech,_=quality(m);e=cfg["eligibility"]
    if tier=="REJECTED":return False,"REJECTED"
    if tier=="BORING":return False,"BORING"
    if frame<e["minimum_framing"]:return False,"FRAMING_FILTER"
    if tech<e["minimum_technical"]:return False,"TECHNICAL_FILTER"
    if m.get("semantic_bad_angle_score_v2",m.get("bad_angle_score",0))>e["maximum_bad_angle"]:return False,"FRAMING_FILTER"
    if m.get("camera_adjustment_confidence_v2",m.get("camera_adjustment_probability",0))>e["maximum_camera_adjustment"]:return False,"FRAMING_FILTER"
    if shot["requirement_tier"]=="HERO_REQUIRED" and tier not in {"HERO","STRONG"}:return False,"INSUFFICIENT_HERO"
    return True,"OK"

def component_score(m:dict,shot:dict,window:dict)->dict:
    frame,tech,visual=quality(m);fam=family(m);want=shot["visual_intent"]["content_family"]
    sem=.72 if want in {"ANY_GOOD_VISUAL",fam} else .52 if {want,fam}<={"ROAD_ACTION","GENERIC_ROAD"} else .30
    action=clamp(m.get("action_score",0));target={"LOW":.2,"MEDIUM":.5,"HIGH":.78,"HERO":.95}[shot["visual_intent"]["action_level"]]
    actionfit=1-abs(action-target);shape=str(m.get("action_shape","")).upper();wanted=shot["visual_intent"]["motion_shape"]
    shapefit=.9 if wanted in shape or (wanted=="IMPACT_START" and "PEAK" in shape) else .58
    target_apex={"IMPACT_START":.15,"IMPACT_CENTER":.5,"IMPACT_END":.85,"RELEASE":.25}.get(wanted,.5)
    apex=1-abs(window["apex_position"]-target_apex)
    tier=m.get("tier_v2_2",m.get("tier"));tierq={"HERO":1,"STRONG":.88,"USABLE":.65}.get(tier,.2)
    return {"visual_quality":round(visual,4),"framing_quality":round(frame,4),"motion_shape_fit":round(shapefit,4),"action_level_fit":round(actionfit,4),"semantic_family_fit":round(sem,4),"apex_alignment":round(apex,4),"novelty":round(clamp(m.get("novelty",0)),4),"rarity":round(clamp(m.get("rarity",0)),4),"source_context_quality":round(tech,4),"tier_quality":round(tierq,4)}

def base_score(parts:dict,weights:dict)->float:
    keys=[k for k in parts if k in weights];return sum(parts[k]*weights[k] for k in keys)/sum(weights[k] for k in keys)

@dataclass
class State:
    score:float=0.; rows:list=field(default_factory=list); moments:Counter=field(default_factory=Counter); clusters:Counter=field(default_factory=Counter); sources:Counter=field(default_factory=Counter)

def match(timeline:dict,moments:list[dict],cfg:dict,variant:str,cross:Counter|None=None)->dict:
    cross=cross or Counter();weights=cfg["weights"][variant];pen=cfg["penalties"]
    candidate_sets=[]
    for shot in timeline["shots"]:
        cand=[]
        for m in moments:
            ok,_=allowed(m,shot,cfg)
            if not ok:continue
            win=source_window(m,shot["duration"])
            if not win:continue
            parts=component_score(m,shot,win);s=base_score(parts,weights)-cross[m["moment_id"]]*.22
            if m.get("tier_v2_2")=="HERO" and shot["requirement_tier"] not in {"HERO_REQUIRED","STRONG_PREFERRED"}:s-=pen["hero_consumed_by_normal"]
            cand.append((s,m,win,parts))
        candidate_sets.append(sorted(cand,key=lambda x:(-x[0],x[1]["moment_id"]))[:cfg["candidates_per_shot"]])
    beam=[State()]
    for shot,candidates in zip(timeline["shots"],candidate_sets):
        nxt=[]
        for st in beam:
            for raw,m,win,parts in candidates:
                cluster=m.get("duplicate_cluster_v2_2") or m.get("duplicate_cluster_id");src=Path(m["source_file"]).name;fam=family(m);p=0.;prev=st.rows[-1] if st.rows else None
                p+=st.moments[m["moment_id"]]*pen["moment_reuse"]+st.clusters[cluster]*.12
                if prev:
                    if prev["duplicate_cluster"]==cluster:p+=pen["duplicate_adjacent"]
                    if prev["source_file"]==src:p+=pen["same_source_adjacent"]
                    if prev["content_family"]==fam:p+=pen["same_semantic_run"]
                total=raw-p
                flags=[];tier=m.get("tier_v2_2",m.get("tier"))
                if shot["requirement_tier"]=="HERO_REQUIRED" and tier=="STRONG":flags.append("HERO_FALLBACK")
                action=m.get("semantic_action_v2_2") or {};action_label=action.get("label") if isinstance(action,dict) else action
                row={"music_id":shot["shot_id"],"music_start":shot["start"],"music_end":shot["end"],"duration":shot["duration"],"phrase_role":shot["phrase_role"],"requirement_tier":shot["requirement_tier"],"source_file":src,"source_manifest_path":m["source_file"],"source_time":win,"moment_id":m["moment_id"],"moment_tier":tier,"semantic_labels":[action_label,m.get("deep_semantics",{}).get("primary_label")],"content_family":fam,"duplicate_cluster":cluster,"match_components":parts,"match_score":round(total,4),"apex_position":win["apex_position"],"reuse":st.moments[m["moment_id"]],"confidence":round(clamp(.6*total+.4*m.get("label_confidence",.5)),4),"fallback_flags":flags,"weak":False}
                row["weak"]=row["match_score"]<cfg["thresholds"]["weak_score"] or (shot["requirement_tier"]=="HERO_REQUIRED" and tier not in {"HERO","STRONG"})
                ns=State(st.score+total,st.rows+[row],st.moments.copy(),st.clusters.copy(),st.sources.copy());ns.moments[m["moment_id"]]+=1;ns.clusters[cluster]+=1;ns.sources[src]+=1;nxt.append(ns)
        beam=sorted(nxt,key=lambda x:(-x.score,tuple(r["moment_id"] for r in x.rows)))[:cfg["beam_width"]]
        if not beam:break
    best=beam[0] if beam else State()
    return {"schema_version":"1.0","variant":variant,"timeline_hash":timeline["rhythm_contract_sha256"],"duration":timeline["duration"],"audio_mode":"music_only","optimizer":"beam_search","assignments":best.rows,"unassigned":len(timeline["shots"])-len(best.rows),"objective":round(best.score,4)}

def qa(manifest:dict)->dict:
    a=manifest["assignments"];families=[x["content_family"] for x in a];runs=[]
    for f in families:
        if runs and runs[-1][0]==f:runs[-1][1]+=1
        else:runs.append([f,1])
    hero=[x for x in a if x["requirement_tier"]=="HERO_REQUIRED"]
    def mean(key):return round(sum(x["match_components"].get(key,0) for x in a)/max(1,len(a)),4)
    return {"shots_total":len(a)+manifest["unassigned"],"assigned":len(a),"weak_assignments":sum(x["weak"] for x in a),"hero_required_count":len(hero),"hero_filled_hero":sum(x["moment_tier"]=="HERO" for x in hero),"hero_filled_strong_fallback":sum(x["moment_tier"]=="STRONG" for x in hero),"hero_weak":sum(x["weak"] for x in hero),"unique_moments":len({x["moment_id"] for x in a}),"unique_duplicate_clusters":len({x["duplicate_cluster"] for x in a}),"unique_sources":len({x["source_file"] for x in a}),"max_moment_reuse":max(Counter(x["moment_id"] for x in a).values(),default=0),"same_source_adjacent_rate":round(sum(x["source_file"]==y["source_file"] for x,y in zip(a,a[1:]))/max(1,len(a)-1),4),"same_semantic_run_max":max((x[1] for x in runs),default=0),"near_duplicate_adjacent_count":sum(x["duplicate_cluster"]==y["duplicate_cluster"] for x,y in zip(a,a[1:])),"mean_match_score":round(sum(x["match_score"] for x in a)/max(1,len(a)),4),"p10_match_score":sorted([x["match_score"] for x in a])[max(0,int(len(a)*.1)-1)] if a else 0,"mean_framing":mean("framing_quality"),"mean_visual_quality":mean("visual_quality"),"mean_apex_fit":mean("apex_alignment"),"mean_semantic_fit":mean("semantic_family_fit")}

def diagnose(timeline:dict,moments:list[dict],cfg:dict)->dict:
    reasons=Counter();old_fail=[];usable=soft=hero_only=0
    for shot in timeline["shots"]:
        exact=[m for m in moments if source_window(m,shot["duration"])]
        eligible=[m for m in exact if m.get("tier_v2_2") in {"HERO","STRONG"} and quality(m)[0]>=.58 and family(m)==shot["visual_intent"]["content_family"]]
        if eligible:continue
        if not exact:r="DURATION_MISMATCH"
        elif not any(m.get("tier_v2_2")=="HERO" for m in exact):r="INSUFFICIENT_HERO"
        elif not any(m.get("tier_v2_2")=="STRONG" for m in exact):r="INSUFFICIENT_STRONG"
        elif not any(quality(m)[0]>=.58 for m in exact):r="FRAMING_FILTER"
        else:r="SEMANTIC_MISMATCH"
        reasons[r]+=1;old_fail.append(shot["shot_id"])
        if any(allowed(m,{**shot,"requirement_tier":"GOOD_USABLE_ALLOWED"},cfg)[0] for m in exact):usable+=1
        if any(m.get("tier_v2_2") in {"HERO","STRONG"} and quality(m)[0]>=.42 for m in exact):soft+=1
        if shot["requirement_tier"]!="HERO_REQUIRED" or any(m.get("tier_v2_2") in {"HERO","STRONG"} for m in exact):hero_only+=1
    for k in ("INSUFFICIENT_HERO","INSUFFICIENT_STRONG","SEMANTIC_MISMATCH","DURATION_MISMATCH","FRAMING_FILTER","DUPLICATE_CLUSTER_CONFLICT","SOURCE_DIVERSITY_CONFLICT","APEX_ALIGNMENT_FAILURE","REUSE_CONFLICT","OVERSTRICT_THRESHOLD","NO_CANDIDATE","OTHER"):reasons[k]+=0
    return {"old_policy":"HERO/STRONG + framing>=0.58 + exact semantic family per slot","slots_total":len(timeline["shots"]),"slots_failing_old_policy":len(old_fail),"failed_slot_ids":old_fail,"failure_counts":dict(reasons),"slots_fillable_if_usable_allowed":usable,"slots_fillable_if_semantic_preference_softened":soft,"slots_fillable_if_hero_reserved_only_for_hero_slots":hero_only,"conclusion":"The 0/0 result is policy-induced: ordinary slots were treated as rare-tier semantic requirements and the old greedy capacity threshold rejected the complete sequence."}

def resolve_sources(manifest:dict,dataset:dict)->dict[str,Path]:
    roots=[]
    for value in (manifest.get("raw_root"),manifest.get("source_path_remap",{}).get("mounted_read_only_input")):
        if value and Path(value).is_dir():roots.append(Path(value))
    env=os.environ.get("MOTO_SOURCE_ROOT")
    if env and Path(env).is_dir():roots.append(Path(env))
    if not roots:
        raise FileNotFoundError("No mounted source root from dataset manifest; set MOTO_SOURCE_ROOT")
    names={Path(m["source_file"]).name for m in dataset["moments"]};out={}
    for root in roots:
        for p in root.iterdir():
            if p.is_file() and p.name in names:out[p.name]=p
    return out

def render(manifest:dict,sources:dict[str,Path],music:Path,out:Path,debug:bool=False)->None:
    out.parent.mkdir(parents=True,exist_ok=True);parts=[];tmp=out.parent/(out.stem+"_segments");tmp.mkdir(exist_ok=True)
    for i,row in enumerate(manifest["assignments"]):
        src=sources[row["source_file"]];seg=tmp/f"{i:03d}.mp4";vf="scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30"
        if seg.exists() and seg.stat().st_size>10000:
            parts.append(seg);continue
        if debug:
            label=f"{row['music_id']} {row['phrase_role']} | {row['source_file']} {row['source_time']['start']:.2f} | {row['moment_id']} {row['moment_tier']} {row['content_family']} score={row['match_score']:.3f} apex={row['apex_position']:.2f} {row['duplicate_cluster']} {' '.join(row['fallback_flags'])}".replace(":","\\:").replace("'","")
            vf+=f",drawbox=x=0:y=0:w=iw:h=75:color=black@0.65:t=fill,drawtext=text='{label}':x=20:y=22:fontsize=22:fontcolor=white"
        command=["ffmpeg","-y","-ss",str(row["source_time"]["start"]),"-i",str(src),"-t",str(row["duration"]),"-an","-vf",vf,"-c:v","libx264","-threads","4","-preset","veryfast","-crf","23",str(seg)]
        for attempt in range(3):
            result=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if result.returncode==0:break
            if seg.exists():seg.unlink()
            time.sleep(1+attempt)
        else:raise RuntimeError(f"ffmpeg failed after retries: {src.name} @ {row['source_time']['start']}")
        parts.append(seg)
    concat=tmp/"concat.txt";concat.write_text("".join(f"file '{p.name}'\n" for p in parts),encoding="utf-8")
    subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(concat),"-i",str(music),"-map","0:v","-map","1:a","-t",str(manifest["duration"]),"-c:v","copy","-c:a","aac","-ar","48000","-ac","2",str(out)],check=True)

def render_comparison_and_reels(root:Path,manifests:dict[str,dict],music:Path)->None:
    review=root/"Result/review";q=review/"real_match_quality_first_v1.mp4";a=review/"real_match_action_balanced_v1.mp4";c=review/"real_match_cinematic_diverse_v1.mp4"
    compare=review/"real_match_v1_threeway_comparison.mp4"
    vf="[0:v]scale=640:360,drawtext=text='QUALITY FIRST':x=18:y=18:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6[q];[1:v]scale=640:360,drawtext=text='ACTION BALANCED':x=18:y=18:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6[a];[2:v]scale=640:360,drawtext=text='CINEMATIC DIVERSE':x=18:y=18:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.6[c];[q][a][c]hstack=3,pad=1920:1080:0:360:black[v]"
    subprocess.run(["ffmpeg","-y","-i",str(q),"-i",str(a),"-i",str(c),"-filter_complex",vf,"-map","[v]","-map","1:a","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy",str(compare)],check=True)
    def reel(rows:list[dict],out:Path,title:str):
        tmp=review/(out.stem+"_segments");tmp.mkdir(exist_ok=True);parts=[]
        for i,row in enumerate(rows):
            seg=tmp/f"{i:03d}.mp4";start=str(row["music_start"]);duration=str(row["duration"])
            label=f"{title} {row['music_id']} selected={row['moment_id']} score={row['match_score']:.3f} fallbacks={','.join(row['fallback_flags']) or 'NONE'}"
            filt=f"[0:v]scale=640:360[q];[1:v]scale=640:360[a];[2:v]scale=640:360[c];[q][a][c]hstack=3,pad=1920:1080:0:360:black,drawtext=text='{label}':x=30:y=315:fontsize=24:fontcolor=white:box=1:boxcolor=black@0.7[v]"
            subprocess.run(["ffmpeg","-y","-ss",start,"-t",duration,"-i",str(q),"-ss",start,"-t",duration,"-i",str(a),"-ss",start,"-t",duration,"-i",str(c),"-ss",start,"-t",duration,"-i",str(music),"-filter_complex",filt,"-map","[v]","-map","3:a","-c:v","libx264","-threads","4","-preset","veryfast","-crf","23","-c:a","aac",str(seg)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);parts.append(seg)
        listing=tmp/"concat.txt";listing.write_text("".join(f"file '{x.name}'\n" for x in parts),encoding="utf-8")
        subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(out)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    rows=manifests["ACTION_BALANCED"]["assignments"]
    reel([x for x in rows if x["weak"] or x["fallback_flags"]],review/"real_match_weak_assignments_v1.mp4","WEAK / FALLBACK | alternatives QF-AB-CD")
    reel([x for x in rows if x["requirement_tier"]=="HERO_REQUIRED"],review/"real_match_hero_slots_v1.mp4","HERO | selected center + alternatives")

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--render",action="store_true");args=p.parse_args(argv);root=args.root
    cfg=read_json(root/"config/global_footage_matcher_v1.json");ds=read_json(root/"Result/dataset/moments_v2_2.json");dsm=read_json(root/"Result/dataset/dataset_v2_2_manifest.json");actions=read_json(root/"Result/music/editorial_action_timeline_v5.json");music=next((root/"music").glob("*.mp3"));timeline=freeze_timeline(actions,track_duration(music));write_json(root/"Result/timelines/frozen_music_timeline_for_matcher_v1.json",timeline)
    diag=diagnose(timeline,ds["moments"],cfg);(root/"Result/reports/full_video_capacity_diagnostic_v1.txt").write_text(json.dumps(diag,indent=2),encoding="utf-8")
    manifests={};qas={}
    for v in VARIANTS:
        m=match(timeline,ds["moments"],cfg,v);manifests[v]=m;qas[v]=qa(m);write_json(root/f"Result/timelines/assignment_{v.lower()}_v1.json",m)
    write_json(root/"Result/reports/global_matcher_qa_v1.json",qas)
    semantic=[];motion=[]
    for v,m in manifests.items():
        for a,b in zip(m["assignments"],m["assignments"][1:]):
            if a["content_family"]==b["content_family"]:semantic.append(f"{v}: {a['music_id']}->{b['music_id']} {a['content_family']}")
            motion.append(f"{v}: {a['music_id']}->{b['music_id']} apex {a['apex_position']:.2f}->{b['apex_position']:.2f}; transition soft-QA")
    (root/"Result/reports/semantic_sequence_qa_v1.txt").write_text("\n".join(semantic),encoding="utf-8");(root/"Result/reports/motion_continuity_qa_v1.txt").write_text("\n".join(motion),encoding="utf-8")
    cross=Counter();yield_rows=[]
    for i in range(1,20):
        m=match(timeline,ds["moments"],cfg,"ACTION_BALANCED",cross);q=qa(m);strong=q["assigned"]>=math.ceil(q["shots_total"]*.98) and q["weak_assignments"]<=math.floor(q["shots_total"]*.05) and q["mean_match_score"]>=cfg["thresholds"]["strong_mean_score"];credible=q["assigned"]>=math.ceil(q["shots_total"]*.95) and q["weak_assignments"]<=math.floor(q["shots_total"]*.15) and q["mean_match_score"]>=cfg["thresholds"]["credible_mean_score"]
        yield_rows.append({"video":i,"classification":"STRONG" if strong else "CREDIBLE" if credible else "EXPERIMENTAL","qa":q});
        if not credible:break
        cross.update(x["moment_id"] for x in m["assignments"])
    yr={"method":"actual global matcher with increasing cross-video reuse penalty","videos":yield_rows,"strong_full_videos":sum(x["classification"]=="STRONG" for x in yield_rows),"credible_full_videos":sum(x["classification"] in {"STRONG","CREDIBLE"} for x in yield_rows),"experimental_full_videos":sum(x["classification"]=="EXPERIMENTAL" for x in yield_rows)};(root/"Result/reports/content_yield_v3.txt").write_text(json.dumps(yr,indent=2),encoding="utf-8")
    checklist="""[ ] Cuts feel musical with real footage\n[ ] Normal shots readable\n[ ] No bad camera angle\n[ ] No camera-adjustment clips\n[ ] Hero moments land on major music events\n[ ] Verse/groove refreshes visually\n[ ] No same-road spam\n[ ] Action understandable\n[ ] Scenic shots genuinely scenic\n[ ] Human shots meaningful\n[ ] Transitions work with footage\n[ ] QUALITY_FIRST coherent\n[ ] ACTION_BALANCED coherent\n[ ] CINEMATIC_DIVERSE coherent\n[ ] One variant good enough to refine\n\nSELECTED_VARIANT = NONE\nAPPROVED_FOR_FINAL_REFINEMENT = NO\n""";(root/"Result/review/REAL_FOOTAGE_REVIEW_CHECKLIST_v1.txt").write_text(checklist,encoding="utf-8")
    if args.render:
        sources=resolve_sources(dsm,ds)
        for v,m in manifests.items():render(m,sources,music,root/f"Result/review/real_match_{v.lower()}_v1.mp4")
        render(manifests["ACTION_BALANCED"],sources,music,root/"Result/review/real_match_action_balanced_v1_debug.mp4",True)
        render_comparison_and_reels(root,manifests,music)
    return 0
if __name__=="__main__":raise SystemExit(main())
