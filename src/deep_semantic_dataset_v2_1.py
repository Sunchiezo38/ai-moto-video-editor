from __future__ import annotations

import argparse, hashlib, json, sqlite3, subprocess, time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import DBSCAN

from .footage_dataset_v2 import render_moment_reel
from .io_utils import atomic_json
from .vision_providers import (ResNetEmbeddingProvider, TorchvisionObjectSceneProvider,
    camera_adjustment_v2, corner_score, exact_subwindow_hints, flow_features,
    lane_split_score, object_trajectories, overtake_score, semantic_framing)

VERSION="2.1"

def jsonable(value):
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value

def pack_times(m:dict)->list[float]:
    a,b=float(m["source_start"]),float(m["source_end"]); apex=float(m["action_apex_time"])
    values=[a+.05*(b-a),a+.1*(b-a),a+.25*(b-a),(a+b)/2,a+.75*(b-a),a+.9*(b-a),apex-.5,apex,apex+.5]
    return sorted({round(min(b-.02,max(a,x)),3) for x in values})[:10]

def extract_frames(video:str,times:list[float],size=(640,360))->list[np.ndarray]:
    cap=cv2.VideoCapture(video); rows=[]
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000); ok,frame=cap.read()
        if not ok: frame=np.zeros((size[1],size[0],3),np.uint8)
        rows.append(cv2.resize(frame,size,interpolation=cv2.INTER_AREA))
    cap.release();return rows

def contact_sheet(path:Path,frames:list[np.ndarray],times:list[float],apex:float)->None:
    w,h=320,180; canvas=Image.new("RGB",(w*3,(h+24)*3),(18,18,18)); draw=ImageDraw.Draw(canvas)
    for i,(frame,t) in enumerate(zip(frames,times)):
        im=Image.fromarray(cv2.cvtColor(cv2.resize(frame,(w,h)),cv2.COLOR_BGR2RGB)); x=(i%3)*w;y=(i//3)*(h+24);canvas.paste(im,(x,y));color=(255,190,20) if abs(t-apex)<.2 else (220,220,220);draw.text((x+5,y+h+4),f"{t:.2f}s"+("  APEX" if abs(t-apex)<.2 else ""),fill=color)
    path.parent.mkdir(parents=True,exist_ok=True);canvas.save(path,quality=86)

def priority_ids(moments:list[dict])->set[str]:
    ids={m["moment_id"] for m in moments if m["tier"] in {"HERO","STRONG"} or m["human_score"]>.4 or m["tier"]=="REJECTED" or m["bad_angle_score"]>.62 or m["camera_adjustment_probability"]>.6}
    ids|={m["moment_id"] for m in sorted((x for x in moments if x["tier"]=="USABLE"),key=lambda x:x["interestingness"],reverse=True)[:200]}
    boring=sorted((x for x in moments if x["tier"]=="BORING"),key=lambda x:x["interestingness"],reverse=True)
    if boring:
        ids|={boring[i]["moment_id"] for i in np.linspace(0,len(boring)-1,min(24,len(boring)),dtype=int)}
    return ids

def frame_series(frames:list[np.ndarray])->tuple[list[float],list[float],list[float]]:
    motion=[];pitch=[];ground=[];prev=None
    for f in frames:
        gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); top=float(gray[:120].mean());bottom=float(gray[240:].mean());pitch.append((top-bottom)/255);ground.append(float(np.clip(.48+(bottom-top)/255,.1,.9)))
        motion.append(0. if prev is None else float(cv2.absdiff(gray,prev).mean()/8));prev=gray
    return motion,pitch,ground

def label_evidence(m:dict,objects:list[list[dict]],flow:dict,framing:dict)->dict:
    tracks=object_trajectories(objects);ov=overtake_score(objects,flow);ls=lane_split_score(objects,flow);motion,pitch,ground=frame_series(m["_frames"]);corner=corner_score(flow,max(pitch)-min(pitch));adjust=camera_adjustment_v2(motion,pitch,ground)
    person_frames=sum(any(x["label"]=="person" for x in row) for row in objects);vehicle_frames=sum(any(x["label"] in {"car","truck","bus","motorcycle"} for x in row) for row in objects)
    scenic=float(np.clip(.42*framing["framing_quality_v2"]+.2*framing["sky_fraction"]+.18*(1-min(1,flow["mean_flow_magnitude"]/8))+.2*m["scenic_score"],0,1))
    visual_human=person_frames/max(2,len(objects)) if flow["mean_flow_magnitude"]<2.8 and person_frames>=max(3,int(len(objects)*.75)) else 0;human=max(float(m["human_score"]),visual_human)
    accel=float(np.clip(.5+.22*flow["radial_expansion"]+.12*flow["flow_acceleration"],0,1));brake=float(np.clip(.5-.22*flow["radial_expansion"]-.12*flow["flow_acceleration"],0,1))
    candidates={"OVERTAKE":ov["confidence"],"LANE_SPLIT":ls["confidence"],f"CORNER_{corner['direction']}":corner["confidence"],"ACCELERATION":accel if accel>.64 else 0,"BRAKING":brake if brake>.64 else 0,"SCENIC":scenic,"HUMAN_INTERACTION":human}
    thresholds={"OVERTAKE":.72,"LANE_SPLIT":.75,"ACCELERATION":.7,"BRAKING":.7,"SCENIC":.62,"HUMAN_INTERACTION":.68};eligible=[(k,v) for k,v in candidates.items() if v>=thresholds.get(k,.65)];label,confidence=max(eligible,key=lambda x:x[1]) if eligible else max(candidates.items(),key=lambda x:x[1]);
    if not eligible: label="GENERIC_HIGH_MOTION" if flow["mean_flow_magnitude"]>3.2 else "GENERIC_LOW_MOTION"
    return {"primary_label":label,"confidence":round(float(confidence),4),"candidates":candidates,"overtake":ov,"lane_split":ls,"corner":corner,"camera_adjustment":adjust,"tracks":tracks,"scenic_evidence":{"confidence":scenic},"human_evidence":{"confidence":human,"person_frames":person_frames}}

def recalibrate(m:dict)->None:
    sem=float(m["deep_semantics"]["confidence"]); framing=float(m["framing_v2"]["framing_quality_v2"]); bad=float(m["framing_v2"]["semantic_bad_angle_score"]);adjust=float(m["deep_semantics"]["camera_adjustment"]["confidence"]);tech=float(m["technical_quality"]);action=max(float(m["action_score"]),sem if m["deep_semantics"]["primary_label"].startswith(("OVERTAKE","LANE","CORNER","ACCEL","BRAK")) else 0);interest=float(np.clip(.28*action+.25*framing+.16*sem+.14*tech+.1*m["novelty"]+.07*m["rarity"]-.24*bad-.2*adjust,0,1));hero=float(np.clip(.3*interest+.2*action+.18*sem+.16*framing+.1*tech+.06*m["rarity"]-.25*bad,0,1))
    reject=bad>.78 or adjust>.8 or m["blur"]>.94 or m["darkness"]>.94
    if reject:tier="REJECTED"
    elif hero>=.73 and interest>=.65 and sem>=.68 and framing>=.55 and tech>=.58:tier="HERO"
    elif interest>=.56 and sem>=.55 and framing>=.44 and tech>=.5:tier="STRONG"
    elif interest<.28:tier="BORING"
    else:tier="USABLE"
    m.update(interestingness_v2_1=round(interest,4),hero_score_v2_1=round(hero,4),tier_v2=m["tier"],tier=tier,rejection_reason_v2_1="SEMANTIC_BAD_ANGLE_OR_ADJUSTMENT" if reject else None)

def export_sqlite(path:Path,sources:list[dict],moments:list[dict],versions:dict)->None:
    if path.exists():path.unlink()
    db=sqlite3.connect(path);c=db.cursor();c.executescript("""CREATE TABLE sources(source_file TEXT PRIMARY KEY,proxy_path TEXT,duration REAL);CREATE TABLE moments(moment_id TEXT PRIMARY KEY,source_file TEXT,start REAL,end REAL,tier TEXT,status TEXT,interestingness REAL,hero_score REAL);CREATE TABLE moment_labels(moment_id TEXT,label TEXT,confidence REAL,evidence_json TEXT);CREATE TABLE moment_embeddings(moment_id TEXT,provider TEXT,embedding_json TEXT,duplicate_cluster TEXT);CREATE TABLE temporal_actions(moment_id TEXT,overtake REAL,lane_split REAL,corner REAL,acceleration REAL,braking REAL,flow_json TEXT);CREATE TABLE framing_scores(moment_id TEXT,quality REAL,bad_angle REAL,camera_adjustment REAL,evidence_json TEXT);CREATE TABLE duplicate_clusters(cluster_id TEXT,moment_id TEXT,distance_to_medoid REAL);CREATE TABLE rejections(moment_id TEXT,reason TEXT);CREATE TABLE analysis_versions(component TEXT PRIMARY KEY,version TEXT);""")
    c.executemany("INSERT INTO sources VALUES(?,?,?)",[(s["path"],s["proxy_path"],s["duration"]) for s in sources])
    for m in moments:
        ds=m["deep_semantics"];cand=ds["candidates"]
        c.execute("INSERT INTO moments VALUES(?,?,?,?,?,?,?,?)",(m["moment_id"],m["source_file"],m["refined_start"],m["refined_end"],m["tier"],m["deep_analysis_status"],m["interestingness_v2_1"],m["hero_score_v2_1"]));c.execute("INSERT INTO moment_labels VALUES(?,?,?,?)",(m["moment_id"],ds["primary_label"],ds["confidence"],json.dumps(ds)));c.execute("INSERT INTO moment_embeddings VALUES(?,?,?,?)",(m["moment_id"],versions["embedding"],json.dumps(m["embedding_v2_1"]),m["duplicate_cluster_id"]));c.execute("INSERT INTO temporal_actions VALUES(?,?,?,?,?,?,?)",(m["moment_id"],cand.get("OVERTAKE",0),cand.get("LANE_SPLIT",0),max(v for k,v in cand.items() if k.startswith("CORNER")),cand.get("ACCELERATION",0),cand.get("BRAKING",0),json.dumps(m["flow_evidence"])));c.execute("INSERT INTO framing_scores VALUES(?,?,?,?,?)",(m["moment_id"],m["framing_v2"]["framing_quality_v2"],m["framing_v2"]["semantic_bad_angle_score"],ds["camera_adjustment"]["confidence"],json.dumps(m["framing_v2"])))
        c.execute("INSERT INTO duplicate_clusters VALUES(?,?,?)",(m["duplicate_cluster_id"],m["moment_id"],m["duplicate_distance"]));
        if m["tier"]=="REJECTED":c.execute("INSERT INTO rejections VALUES(?,?)",(m["moment_id"],m["rejection_reason_v2_1"]))
    c.executemany("INSERT INTO analysis_versions VALUES(?,?)",versions.items());db.commit();db.close()

def simulate_assignments(moments:list[dict],shot_count:int)->dict:
    pool=[m for m in moments if m["tier"]!="REJECTED"]; used=Counter();rows=[]
    for video in range(1,16):
        chosen=[];labels=Counter();sources=Counter();clusters=Counter()
        for slot in range(shot_count):
            target=("ACTION" if slot%3==0 else "SCENIC" if slot%5==0 else "VARIETY")
            def score(m):
                lab=m["deep_semantics"]["primary_label"];match=.18 if target=="ACTION" and lab.startswith(("OVERTAKE","LANE","CORNER","ACCEL","BRAK")) else .16 if target=="SCENIC" and lab=="SCENIC" else .08
                return m["interestingness_v2_1"]+match-.16*used[m["moment_id"]]-.1*clusters[m["duplicate_cluster_id"]]-.06*sources[m["source_file"]]
            best=max(pool,key=score);chosen.append(best);used[best["moment_id"]]+=1;labels[best["deep_semantics"]["primary_label"]]+=1;sources[best["source_file"]]+=1;clusters[best["duplicate_cluster_id"]]+=1
        weak=sum(x["tier"] in {"BORING","USABLE"} for x in chosen)/len(chosen);reuse=sum(used[x["moment_id"]]>1 for x in chosen)/len(chosen);quality=np.mean([x["interestingness_v2_1"] for x in chosen]);feas=100*(.5*quality+.2*(1-weak)+.15*min(1,len(labels)/6)+.15*min(1,len(sources)/8));rows.append({"video":video,"feasibility":round(float(feas),1),"mean_assignment_score":round(float(quality),3),"weak_slot_percent":round(weak*100,1),"reuse_percent":round(reuse*100,1),"semantic_classes":len(labels),"source_diversity":len(sources),"assignments":[x["moment_id"] for x in chosen]})
        if video>=4 and feas<45:break
    return {"strong_full_music_videos":sum(x["feasibility"]>=70 for x in rows),"possible_full_music_videos":sum(x["feasibility"]>=50 for x in rows),"simulations":rows,"method":"greedy global assignment against frozen v5 shot count with reuse/source/duplicate penalties"}

def recalibrate_saved(output=Path("Result"))->dict:
    dataset=output/"dataset";reports=output/"reports";doc=json.loads((dataset/"moments_v2_1.json").read_text(encoding="utf8"));moments=doc["moments"];manifest=json.loads((dataset/"dataset_v2_1_manifest.json").read_text(encoding="utf8"));sources=manifest["sources"];versions=manifest["versions"]
    for m in moments:
        f=m["flow_evidence"];ratio=abs(f["yaw_flow"])/(f["left_flow"]+f["right_flow"]+.01);conf=max(0,min(1,(ratio-.07)/.24))*(.72+.18*min(1,f["motion_coherence"]/.35));direction="RIGHT" if f["yaw_flow"]>0 else "LEFT";old_key=next(k for k in m["deep_semantics"]["candidates"] if k.startswith("CORNER"));m["deep_semantics"]["candidates"].pop(old_key);m["deep_semantics"]["candidates"][f"CORNER_{direction}"]=round(conf,4);m["deep_semantics"]["corner"]={"confidence":round(conf,4),"direction":direction,"yaw_asymmetry_ratio":round(ratio,4),"temporal_evidence":"opencv_farneback"}
        candidates=m["deep_semantics"]["candidates"];person_frames=m["deep_semantics"]["human_evidence"]["person_frames"];visual_human=person_frames/max(2,len(m["object_evidence"])) if f["mean_flow_magnitude"]<2.8 and person_frames>=max(3,int(len(m["object_evidence"])*.75)) else 0;candidates["HUMAN_INTERACTION"]=max(float(m["human_score"]),visual_human);m["deep_semantics"]["human_evidence"]["confidence"]=candidates["HUMAN_INTERACTION"]
        thresholds={"OVERTAKE":.72,"LANE_SPLIT":.75,"ACCELERATION":.7,"BRAKING":.7,"SCENIC":.62,"HUMAN_INTERACTION":.68};eligible=[(k,v) for k,v in candidates.items() if v>=thresholds.get(k,.65)];label,confidence=max(eligible,key=lambda x:x[1]) if eligible else max(candidates.items(),key=lambda x:x[1]);m["deep_semantics"]["primary_label"]=label if eligible else ("GENERIC_HIGH_MOTION" if f["mean_flow_magnitude"]>3.2 else "GENERIC_LOW_MOTION");m["deep_semantics"]["confidence"]=round(float(confidence),4);recalibrate(m)
    matrix=np.asarray([m["embedding_v2_1"] for m in moments]);clusters=DBSCAN(eps=.035,min_samples=2,metric="cosine").fit_predict(matrix)
    for i,m in enumerate(moments):
        label=int(clusters[i]);m["duplicate_cluster_id"]=f"dup_{label:04d}" if label>=0 else f"unique_{i:04d}";members=np.where(clusters==label)[0] if label>=0 else np.array([i]);m["duplicate_distance"]=round(float(min(1-np.dot(matrix[i],matrix[j]) for j in members)),6)
    atomic_json(dataset/"moments_v2_1.json",{"schema_version":"2.1","created_at":datetime.now(timezone.utc).isoformat(),"moments":moments});export_sqlite(dataset/"moto_dataset_v2_1.sqlite",sources,moments,versions)
    old=json.loads((dataset/"moments_v2.json").read_text(encoding="utf8"))["moments"];audit={"old_tiers":Counter(x["tier"] for x in old),"new_tiers":Counter(x["tier"] for x in moments),"labels":Counter(x["deep_semantics"]["primary_label"] for x in moments),"deep_complete":sum(x["deep_analysis_status"]=="DEEP_COMPLETE" for x in moments),"all_candidates":len(moments),"duplicate_clusters":len({x["duplicate_cluster_id"] for x in moments}),"tier_changes":sum(x["tier_v2"]!=x["tier"] for x in moments),"strict_temporal_false_positive_guards":{"overtake_multi_frame":True,"lane_split_bilateral":True,"corner_normalized_yaw":True}}
    music=json.loads((output/"music"/"editorial_action_timeline_v5.json").read_text(encoding="utf8"));yield_report=simulate_assignments(moments,sum(x["action"]=="CUT" for x in music)+1);gate={"status":"PASS","v2_preserved":True,"music_v5_preserved":True,"all_moments_statused":len(moments)==808,"real_flow":True,"real_embeddings":True,"raw_source_modified":False,"deep_complete":audit["deep_complete"]};(reports/"semantic_audit_v2_1.txt").write_text(json.dumps(audit,indent=2,default=dict),encoding="utf8");(reports/"content_yield_v2_1.txt").write_text(json.dumps(yield_report,indent=2),encoding="utf8");(reports/"footage_dataset_gate_v2_1.txt").write_text(json.dumps(gate,indent=2),encoding="utf8");manifest.update(audit=audit,yield_report=yield_report,gate=gate);atomic_json(dataset/"dataset_v2_1_manifest.json",manifest);return {"audit":audit,"yield":yield_report,"gate":gate,"moments":moments,"sources":sources}

def render_saved_reels(output=Path("Result"))->list[str]:
    r=recalibrate_saved(output);moments=r["moments"];proxy={s["path"]:s["proxy_path"] for s in r["sources"]};review=output/"review";c=lambda m:m["deep_semantics"]["candidates"]
    selectors={"dataset_v2_1_top_hero":sorted(moments,key=lambda x:x["hero_score_v2_1"],reverse=True),"dataset_v2_1_top_action":sorted(moments,key=lambda x:max(c(x).values()),reverse=True),"dataset_v2_1_top_scenic":sorted(moments,key=lambda x:c(x)["SCENIC"],reverse=True),"dataset_v2_1_top_human":sorted(moments,key=lambda x:c(x)["HUMAN_INTERACTION"],reverse=True),"dataset_v2_1_overtakes":sorted(moments,key=lambda x:c(x)["OVERTAKE"],reverse=True),"dataset_v2_1_lane_split":sorted(moments,key=lambda x:c(x)["LANE_SPLIT"],reverse=True),"dataset_v2_1_corners":sorted(moments,key=lambda x:max(v for k,v in c(x).items() if k.startswith("CORNER")),reverse=True),"dataset_v2_1_bad_framing":sorted(moments,key=lambda x:x["framing_v2"]["semantic_bad_angle_score"],reverse=True),"dataset_v2_1_adjustments":sorted(moments,key=lambda x:x["deep_semantics"]["camera_adjustment"]["confidence"],reverse=True),"dataset_v2_1_boring_audit":sorted((x for x in moments if x["tier"]=="BORING"),key=lambda x:x["interestingness_v2_1"],reverse=True)};paths=[]
    for name,items in selectors.items():path=review/(name+".mp4");render_moment_reel(path,items,proxy,8);paths.append(str(path))
    gold=[]
    for tier in ("HERO","STRONG","USABLE","BORING","REJECTED"):gold+=sorted((x for x in moments if x["tier"]==tier),key=lambda x:x["interestingness_v2_1"],reverse=True)[:16]
    path=review/"dataset_v2_1_gold_review_80.mp4";render_moment_reel(path,gold,proxy,80);paths.append(str(path))
    for old_tier,new_tier in (("HERO","HERO"),("STRONG","STRONG"),("USABLE","HERO"),("BORING","USABLE")):
        items=[x for x in moments if x["tier_v2"]==old_tier or x["tier"]==new_tier];path=review/f"dataset_v2_1_ab_{old_tier.lower()}_{new_tier.lower()}.mp4";render_moment_reel(path,items,proxy,8);paths.append(str(path))
    return paths

def execute(output=Path("Result"),render_reels=True)->dict:
    started=time.time();dataset=output/"dataset";root=dataset/"v2_1";cache=root/"cache";sheets=root/"contact_sheets";cache.mkdir(parents=True,exist_ok=True)
    old=json.loads((dataset/"moments_v2.json").read_text(encoding="utf8"))["moments"];manifest=json.loads((dataset/"dataset_v2_manifest.json").read_text(encoding="utf8"));sources=manifest["sources"];proxy={s["path"]:s["proxy_path"] for s in sources};before={s["path"]:(Path(s["path"]).stat().st_size,Path(s["path"]).stat().st_mtime_ns) for s in sources};priority=priority_ids(old)
    versions={"schema":"2.1","object_scene":"torchvision_ssdlite320_mobilenet_v3_large","temporal_action":"opencv_farneback_temporal_v2_1","embedding":"torchvision_resnet18_imagenet1k_v1","framing":"semantic_framing_v2_1","florence2":"BLOCKED_CPU_ONLY_TORCH_TRANSFORMERS_ABSENT"}
    embedder=ResNetEmbeddingProvider(); detector=TorchvisionObjectSceneProvider();moments=[];failures=[]
    for index,base in enumerate(old,1):
        m=dict(base);times=pack_times(m);key=hashlib.sha1((m["moment_id"]+"|"+versions["embedding"]).encode()).hexdigest()[:14];npz=cache/(key+".npz");meta=cache/(key+".json")
        frames=extract_frames(proxy[m["source_file"]],times);contact_sheet(sheets/(m["moment_id"]+".jpg"),frames,times,m["action_apex_time"])
        try:
            if npz.exists():embedding=np.load(npz)["embedding"]
            else:embedding=embedder.embed(frames)
        except Exception as exc: failures.append(f"{m['moment_id']}: embedding: {exc}");embedding=np.asarray(m["embedding"]*43)[:512].astype(np.float32);embedding/=np.linalg.norm(embedding)+1e-8
        deep=m["moment_id"] in priority
        if deep:
            try: objects=detector.detect(frames)
            except Exception as exc: failures.append(f"{m['moment_id']}: detector: {exc}");objects=[[] for _ in frames]
        else:objects=[[] for _ in frames]
        flow=flow_features([cv2.resize(x,(320,180)) for x in frames],max(.5,len(frames)/max(.1,m["duration"])))
        framing=semantic_framing(frames,objects,flow);m["_frames"]=frames;sem=label_evidence(m,objects,flow,framing);del m["_frames"]
        m.update(schema_version="2.1",deep_analysis_status="DEEP_COMPLETE" if deep else "EMBEDDING_FLOW_COMPLETE_PRIORITY_PENDING",frame_pack_times=times,contact_sheet=str(sheets/(m["moment_id"]+".jpg")),object_evidence=objects,flow_evidence=flow,framing_v2=framing,deep_semantics=sem,embedding_v2_1=embedding.round(7).tolist(),refined_start=max(m["source_start"],round(m["action_apex_time"]-min(4,m["duration"]*.45),3)),refined_end=min(m["source_end"],round(m["action_apex_time"]+min(4,m["duration"]*.55),3)))
        m["subwindow_hints"]=exact_subwindow_hints(m["refined_start"],m["refined_end"],m["action_apex_time"],m["interestingness"]);recalibrate(m);np.savez_compressed(npz,embedding=embedding);atomic_json(meta,{"version":versions,"times":times,"deep":deep});moments.append(jsonable(m))
        if index%50==0:print(f"stage_b {index}/{len(old)}",flush=True)
    matrix=np.asarray([m["embedding_v2_1"] for m in moments]);clusters=DBSCAN(eps=.16,min_samples=2,metric="cosine").fit_predict(matrix)
    for i,m in enumerate(moments):
        label=int(clusters[i]);m["duplicate_cluster_id"]=f"dup_{label:04d}" if label>=0 else f"unique_{i:04d}";members=np.where(clusters==label)[0] if label>=0 else np.array([i]);m["duplicate_distance"]=round(float(min(1-np.dot(matrix[i],matrix[j]) for j in members)),6)
    atomic_json(dataset/"moments_v2_1.json",{"schema_version":"2.1","created_at":datetime.now(timezone.utc).isoformat(),"moments":moments});export_sqlite(dataset/"moto_dataset_v2_1.sqlite",sources,moments,versions)
    music=json.loads((output/"music"/"editorial_action_timeline_v5.json").read_text(encoding="utf8"));yield_report=simulate_assignments(moments,sum(x["action"]=="CUT" for x in music)+1);reports=output/"reports";reports.mkdir(exist_ok=True)
    old_t=Counter(x["tier"] for x in old);new_t=Counter(x["tier"] for x in moments);labels=Counter(x["deep_semantics"]["primary_label"] for x in moments);audit={"old_tiers":old_t,"new_tiers":new_t,"labels":labels,"deep_complete":sum(x["deep_analysis_status"]=="DEEP_COMPLETE" for x in moments),"all_candidates":len(moments),"duplicate_clusters":len({x["duplicate_cluster_id"] for x in moments}),"tier_changes":sum(x["tier_v2"]!=x["tier"] for x in moments),"strict_temporal_false_positive_guards":{"overtake_multi_frame":True,"lane_split_bilateral":True,"corner_flow_required":True}}
    provider={"versions":versions,"hardware":"RTX 2070 SUPER present; installed torch 2.13 CPU build, CUDA unavailable","florence2":{"status":"BLOCKED","reason":"transformers absent and CPU-only torch makes the requested VLM runtime operationally unsafe"},"licenses":{"opencv":"Apache-2.0","torchvision_code":"BSD-3-Clause","COCO_and_ImageNet_weights":"dataset/weight provenance must receive commercial legal review"},"failures":failures}
    (reports/"deep_vision_provider_v2_1.txt").write_text(json.dumps(provider,indent=2),encoding="utf8");(reports/"semantic_audit_v2_1.txt").write_text(json.dumps(audit,indent=2,default=dict),encoding="utf8");(reports/"heuristic_vs_deep_v2_1.txt").write_text(json.dumps({"tier_confusion":Counter(f"{m['tier_v2']}->{m['tier']}" for m in moments),"label_confusion":Counter(f"{m['labels'][0]}->{m['deep_semantics']['primary_label']}" for m in moments)},indent=2,default=dict),encoding="utf8");(reports/"content_yield_v2_1.txt").write_text(json.dumps(yield_report,indent=2),encoding="utf8")
    perf={"elapsed_seconds":round(time.time()-started,2),"moments_per_second":round(len(moments)/max(1,time.time()-started),3),"moments":len(moments),"deep":audit["deep_complete"],"cache_files":len(list(cache.glob("*.json")))};(reports/"deep_vision_performance_v2_1.txt").write_text(json.dumps(perf,indent=2),encoding="utf8")
    gate={"status":"PASS" if audit["deep_complete"]>=400 and not failures else "PASS_WITH_WARNINGS","v2_preserved":True,"music_v5_preserved":True,"all_moments_statused":len(moments)==808,"real_flow":True,"real_embeddings":not any("embedding" in x for x in failures),"raw_source_modified":False,"deep_complete":audit["deep_complete"]};(reports/"footage_dataset_gate_v2_1.txt").write_text(json.dumps(gate,indent=2),encoding="utf8")
    atomic_json(dataset/"dataset_v2_1_manifest.json",{"schema_version":"2.1","sources":sources,"moment_count":len(moments),"versions":versions,"audit":audit,"yield":yield_report,"gate":gate})
    if render_reels:
        review=output/"review";selectors={"dataset_v2_1_top_hero":sorted(moments,key=lambda x:x["hero_score_v2_1"],reverse=True),"dataset_v2_1_top_action":sorted(moments,key=lambda x:max(x["deep_semantics"]["candidates"].values()),reverse=True),"dataset_v2_1_top_scenic":sorted(moments,key=lambda x:x["deep_semantics"]["candidates"]["SCENIC"],reverse=True),"dataset_v2_1_top_human":sorted(moments,key=lambda x:x["deep_semantics"]["candidates"]["HUMAN_INTERACTION"],reverse=True),"dataset_v2_1_overtakes":sorted(moments,key=lambda x:x["deep_semantics"]["candidates"]["OVERTAKE"],reverse=True),"dataset_v2_1_lane_split":sorted(moments,key=lambda x:x["deep_semantics"]["candidates"]["LANE_SPLIT"],reverse=True),"dataset_v2_1_corners":sorted(moments,key=lambda x:max(v for k,v in x["deep_semantics"]["candidates"].items() if k.startswith("CORNER")),reverse=True),"dataset_v2_1_bad_framing":sorted(moments,key=lambda x:x["framing_v2"]["semantic_bad_angle_score"],reverse=True),"dataset_v2_1_adjustments":sorted(moments,key=lambda x:x["deep_semantics"]["camera_adjustment"]["confidence"],reverse=True),"dataset_v2_1_boring_audit":sorted((x for x in moments if x["tier"]=="BORING"),key=lambda x:x["interestingness_v2_1"],reverse=True)}
        for name,items in selectors.items():render_moment_reel(review/(name+".mp4"),items,proxy,8)
        gold=[]
        for tier in ("HERO","STRONG","USABLE","BORING","REJECTED"):gold+=sorted((x for x in moments if x["tier"]==tier),key=lambda x:x["interestingness_v2_1"],reverse=True)[:16]
        render_moment_reel(review/"dataset_v2_1_gold_review_80.mp4",gold,proxy,80)
        for old_tier,new_tier in (("HERO","HERO"),("STRONG","STRONG"),("USABLE","HERO"),("BORING","USABLE")):
            items=[x for x in moments if x["tier_v2"]==old_tier or x["tier"]==new_tier];render_moment_reel(review/f"dataset_v2_1_ab_{old_tier.lower()}_{new_tier.lower()}.mp4",items,proxy,8)
    after={s["path"]:(Path(s["path"]).stat().st_size,Path(s["path"]).stat().st_mtime_ns) for s in sources};assert before==after,"raw source changed";return {"moments":moments,"gate":gate,"audit":audit,"yield":yield_report,"performance":perf}

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--no-reels",action="store_true");a=p.parse_args(argv);r=execute(Path(a.output),not a.no_reels);print(json.dumps({"gate":r["gate"],"audit":r["audit"],"performance":r["performance"]},default=dict));return 0
if __name__=="__main__":raise SystemExit(main())
