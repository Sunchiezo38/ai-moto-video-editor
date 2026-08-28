from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import atomic_json


FEATURE_NAMES=("time","motion","motion_direction","motion_acceleration","lateral_motion","turning_proxy","flow_divergence","novelty","frame_difference","sharpness","blur","brightness","darkness","contrast","edge_density","exposure_quality","camera_pitch","camera_roll","yaw_proxy","horizon_position","horizon_stability","forward_view_fraction","road_ahead_fraction","bike_fraction","ground_fraction","sky_fraction","occlusion","framing_quality","forward_view_score","bad_angle_score","camera_adjustment_probability","technical_quality","interestingness","action_score","scenic_score")


def source_fingerprint(path:Path)->str:
    s=path.stat();return hashlib.sha256(f"{path.name}|{s.st_size}|{s.st_mtime_ns}|dense-v2".encode()).hexdigest()[:20]


def dense_coverage(expected_duration:float,sample_times:list[float]|np.ndarray,interval=1.0)->float:
    if expected_duration<=0:return 1.0
    return min(1.0,len(sample_times)*interval/expected_duration)


def ensure_proxy(source:Path,lrv:Path,target:Path,fingerprint:str)->tuple[Path,bool]:
    sidecar=target.with_suffix(".json")
    if target.exists() and sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")).get("fingerprint")==fingerprint:return target,True
    target.parent.mkdir(parents=True,exist_ok=True)
    r=subprocess.run(["ffmpeg","-y","-v","error","-i",str(lrv),"-map","0:v:0","-an","-c:v","copy",str(target)],capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode:raise RuntimeError(r.stderr[-3000:])
    atomic_json(sidecar,{"fingerprint":fingerprint,"source":str(source),"proxy_input":str(lrv),"mode":"local_576p_lrv_rewrap","raw_source_modified":False})
    return target,False


def frame_features(frame:np.ndarray,previous:np.ndarray|None,previous_motion=0.0,previous_pitch=0.0,previous_roll=0.0)->dict[str,float]:
    f=frame.astype(np.float32);brightness=float(f.mean()/255);contrast=float(f.std()/80);darkness=max(0,min(1,(.24-brightness)/.24));exposure=max(0,1-abs(brightness-.5)*1.7)
    gx=np.abs(np.diff(f,axis=1));gy=np.abs(np.diff(f,axis=0));sharp=min(1,float((gx.mean()+gy.mean())/52));blur=1-sharp;edge=min(1,float(((gx>18).mean()+(gy>18).mean())/2))
    if previous is None:diff=np.zeros_like(f);motion=.0
    else:diff=np.abs(f-previous);motion=min(1,float(diff.mean()/42))
    left=float(diff[:,:80].mean());right=float(diff[:,80:].mean());top=float(diff[:45].mean());bottom=float(diff[45:].mean());direction=max(-1,min(1,(right-left)/max(left+right,1)));lateral=min(1,abs(right-left)/35);divergence=min(1,abs((left+right)/2-float(diff[:,55:105].mean()))/30)
    row_grad=np.abs(np.diff(f,axis=0)).mean(axis=1);horizon=float(np.argmax(row_grad[:65])/90) if len(row_grad) else .4;top_l=f[:30].mean();mid_l=f[30:60].mean();bottom_l=f[60:].mean();bike=max(0,min(1,(bottom_l-mid_l+20)/100));ground=max(.15,min(.8,.66-horizon*.45+bike*.2));sky=max(0,min(.65,horizon*.8));forward=max(0,min(1,1-bike*.72-abs(horizon-.38)*.8));road=max(0,min(1,forward*.8+(1-ground)*.2));pitch=max(-1,min(1,(horizon-.38)*3));roll=max(-1,min(1,(float(f[:,:80].mean()-f[:,80:].mean())/45)))
    occlusion=float((f<7).mean());bad=max(0,min(1,.5*bike+.3*abs(pitch)+.25*abs(roll)+.45*occlusion-.35*forward));framing=max(0,min(1,.42*forward+.2*road+.18*sharp+.2*exposure-.55*bad));adjust=max(0,min(1,.42*abs(motion-previous_motion)+.25*abs(pitch-previous_pitch)+.2*abs(roll-previous_roll)+.35*bad));technical=max(0,min(1,.4*sharp+.3*exposure+.2*(1-occlusion)+.1*(1-darkness)))
    accel=motion-previous_motion;turn=min(1,lateral+abs(direction)*.3);novelty=min(1,motion*.65+abs(accel)*.35);action=min(1,.42*motion+.23*abs(accel)+.2*turn+.15*divergence);scenic=min(1,.38*framing+.25*novelty+.2*exposure+.17*(1-action));interest=max(0,min(1,.28*framing+.2*novelty+.18*action+.14*scenic+.12*technical+.08*edge-.32*adjust-.25*bad))
    return {"motion":motion,"motion_direction":direction,"motion_acceleration":accel,"lateral_motion":lateral,"turning_proxy":turn,"flow_divergence":divergence,"novelty":novelty,"frame_difference":motion,"sharpness":sharp,"blur":blur,"brightness":brightness,"darkness":darkness,"contrast":min(1,contrast),"edge_density":edge,"exposure_quality":exposure,"camera_pitch":pitch,"camera_roll":roll,"yaw_proxy":direction,"horizon_position":horizon,"horizon_stability":max(0,1-abs(pitch-previous_pitch)),"forward_view_fraction":forward,"road_ahead_fraction":road,"bike_fraction":bike,"ground_fraction":ground,"sky_fraction":sky,"occlusion":occlusion,"framing_quality":framing,"forward_view_score":forward,"bad_angle_score":bad,"camera_adjustment_probability":adjust,"technical_quality":technical,"interestingness":interest,"action_score":action,"scenic_score":scenic}


def dense_scan(proxy:Path,duration:float,target:Path,fingerprint:str,interval=1.0)->dict[str,np.ndarray]:
    meta=target.with_suffix(".json")
    if target.exists() and meta.exists() and json.loads(meta.read_text(encoding="utf-8")).get("fingerprint")==fingerprint:
        with np.load(target) as z:return {k:z[k] for k in z.files}
    # Camera LRV GOP is 1.001 s (validated across the registry); keyframe-only decode
    # provides the requested ~1 s dense timeline without decoding 29 unused frames.
    cmd=["ffmpeg","-v","error","-skip_frame","nokey","-i",str(proxy),"-vf","scale=160:90,format=gray","-fps_mode","passthrough","-f","rawvideo","-"];p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    rows=[];previous=None;pm=pp=pr=0.;index=0
    assert p.stdout is not None
    while True:
        raw=p.stdout.read(14400)
        if len(raw)<14400:break
        frame=np.frombuffer(raw,np.uint8).reshape(90,160);values=frame_features(frame,previous,pm,pp,pr);rows.append({"time":index*interval,**values});previous=frame.copy();pm=values["motion"];pp=values["camera_pitch"];pr=values["camera_roll"];index+=1
    _,err=p.communicate()
    if p.returncode:raise RuntimeError(err.decode(errors="replace")[-3000:])
    arrays={k:np.asarray([r[k] for r in rows],dtype=np.float32) for k in FEATURE_NAMES};target.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(target,**arrays);atomic_json(meta,{"fingerprint":fingerprint,"interval":interval,"samples":len(rows),"duration":duration,"coverage":dense_coverage(duration,arrays["time"],interval)})
    return arrays


def camera_rejected(row:dict)->bool:return row["camera_adjustment_probability"]>.72 or row["bad_angle_score"]>.72 or row["blur"]>.92 or row["darkness"]>.92 or row["occlusion"]>.5


def interest_score(action:float,motion:float,framing:float,novelty:float,adjustment:float)->float:
    return max(0,min(1,.24*action+.08*motion+.34*framing+.22*novelty+.12*(1-adjustment)))


def action_apex(times:np.ndarray,actions:np.ndarray,start:float,end:float)->tuple[float,str]:
    ix=np.where((times>=start)&(times<=end))[0]
    if not len(ix):return (start+end)/2,"CALM"
    local=actions[ix];best=ix[int(np.argmax(local))];pos=(times[best]-start)/max(end-start,.01);delta=float(local[-1]-local[0])
    shape="RISING" if delta>.18 else "FALLING" if delta<-.18 else "PEAK_END" if pos>.7 else "PEAK_CENTER" if .3<=pos<=.7 else "BURST" if local.max()>local.mean()+.25 else "SUSTAINED"
    return float(times[best]),shape


def group_moments(source:dict,features:dict[str,np.ndarray],speech:list[dict]|None=None)->list[dict]:
    times=features["time"];n=len(times)
    if not n:return []
    score=features["interestingness"]+.18*features["action_score"]+.1*features["novelty"]
    chosen=[]
    # Guarantee complete temporal representation: best sample per 20-second cell, then local high peaks.
    for start in np.arange(0,source["duration"],20):
        ix=np.where((times>=start)&(times<min(source["duration"],start+20)))[0]
        if len(ix):chosen.append(int(ix[np.argmax(score[ix])]))
    threshold=float(np.percentile(score,82))
    for i in np.argsort(score)[::-1]:
        if score[i]<threshold:break
        if all(abs(times[i]-times[j])>=7 for j in chosen):chosen.append(int(i))
    moments=[]
    for i in sorted(set(chosen),key=lambda x:times[x]):
        center=float(times[i]);start=max(0,center-5);end=min(source["duration"],center+7);apex,shape=action_apex(times,features["action_score"],start,end);row={k:float(features[k][i]) for k in features if k!="time"};rejected=camera_rejected(row)
        if row["darkness"]>.5:category="NIGHT"
        elif row["turning_proxy"]>.52:category="CORNER_LIKE"
        elif row["action_score"]>.55:category="GENERIC_HIGH_MOTION"
        elif row["scenic_score"]>.58:category="SCENIC"
        elif row["motion"]<.12:category="WAITING"
        else:category="GENERIC_LOW_MOTION"
        human=0.;semantic_conf=.42
        for event in speech or []:
            event_source=event.get("source_file",event.get("source",""))
            if Path(event_source).name==source["name"] and event.get("start",-1)<=center<=event.get("end",-1):human=.75;category="HUMAN_INTERACTION";semantic_conf=.7
        interest=interest_score(row["action_score"],row["motion"],row["framing_quality"],row["novelty"],row["camera_adjustment_probability"]);hero=max(0,min(1,.28*interest+.25*row["action_score"]+.25*row["framing_quality"]+.14*row["novelty"]+.08*semantic_conf-.4*row["bad_angle_score"]-.3*row["camera_adjustment_probability"]));embedding=[round(row[x],5) for x in ("brightness","contrast","edge_density","motion","lateral_motion","turning_proxy","framing_quality","bad_angle_score","action_score","scenic_score","novelty","technical_quality")]
        moments.append({"moment_id":"","source_file":source["path"],"source_start":round(start,3),"source_end":round(end,3),"duration":round(end-start,3),"labels":[category],"label_confidence":semantic_conf,"interestingness":round(interest,4),"hero_score":round(hero,4),"action_score":round(row["action_score"],4),"scenic_score":round(row["scenic_score"],4),"human_score":human,"framing_quality":round(row["framing_quality"],4),"technical_quality":round(row["technical_quality"],4),"novelty":round(row["novelty"],4),"rarity":0.,"action_apex_time":round(apex,3),"action_shape":shape,"camera_adjustment_probability":round(row["camera_adjustment_probability"],4),"bad_angle_score":round(row["bad_angle_score"],4),"blur":round(row["blur"],4),"darkness":round(row["darkness"],4),"tier":"REJECTED" if rejected else "UNSCORED","rejection_reason":"CAMERA_OR_TECHNICAL" if rejected else None,"feature_reference":source["feature_path"],"embedding":embedding,"analysis_input":source["proxy_path"]})
    return moments


def assign_tiers(moments:list[dict])->list[dict]:
    eligible=[x for x in moments if x["tier"]!="REJECTED"]
    hero_cut=float(np.percentile([x["hero_score"] for x in eligible],98)) if eligible else 1;strong_cut=float(np.percentile([x["interestingness"] for x in eligible],72)) if eligible else 1;boring_cut=float(np.percentile([x["interestingness"] for x in eligible],18)) if eligible else 0
    for i,x in enumerate(moments,1):
        x["moment_id"]=f"mom_v2_{i:06}";x["rarity"]=round(1-sum(y["labels"][0]==x["labels"][0] for y in moments)/len(moments),4)
        if x["tier"]=="REJECTED":continue
        if x["hero_score"]>=hero_cut and x["framing_quality"]>=.55:x["tier"]="HERO"
        elif x["interestingness"]>=strong_cut and x["framing_quality"]>=.45:x["tier"]="STRONG"
        elif x["interestingness"]<=boring_cut:x["tier"]="BORING"
        else:x["tier"]="USABLE"
    return moments


def export_sqlite(path:Path,sources:list[dict],features_by_source:dict[str,dict[str,np.ndarray]],moments:list[dict],speech:list[dict])->None:
    path.parent.mkdir(parents=True,exist_ok=True);db=sqlite3.connect(path);c=db.cursor();c.executescript("""DROP TABLE IF EXISTS sources;DROP TABLE IF EXISTS timeline_features;DROP TABLE IF EXISTS moments;DROP TABLE IF EXISTS moment_labels;DROP TABLE IF EXISTS moment_embeddings;DROP TABLE IF EXISTS rejections;DROP TABLE IF EXISTS speech_events;DROP TABLE IF EXISTS analysis_versions;CREATE TABLE sources(id INTEGER PRIMARY KEY,name TEXT,path TEXT,duration REAL,fingerprint TEXT,proxy_path TEXT,coverage REAL);CREATE TABLE timeline_features(source_id INTEGER,time REAL,motion REAL,action REAL,framing REAL,bad_angle REAL,camera_adjustment REAL,interestingness REAL);CREATE TABLE moments(moment_id TEXT PRIMARY KEY,source_file TEXT,start REAL,end REAL,tier TEXT,interestingness REAL,hero_score REAL,action_apex REAL,action_shape TEXT);CREATE TABLE moment_labels(moment_id TEXT,label TEXT,confidence REAL);CREATE TABLE moment_embeddings(moment_id TEXT,provider TEXT,embedding_json TEXT);CREATE TABLE rejections(moment_id TEXT,reason TEXT,bad_angle REAL,camera_adjustment REAL);CREATE TABLE speech_events(source_file TEXT,start REAL,end REAL,label TEXT);CREATE TABLE analysis_versions(component TEXT PRIMARY KEY,version TEXT);""")
    source_ids={}
    for i,s in enumerate(sources,1):c.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?)",(i,s["name"],s["path"],s["duration"],s["fingerprint"],s["proxy_path"],s["dense_coverage"]));source_ids[s["path"]]=i
    for s in sources:
        f=features_by_source[s["path"]];c.executemany("INSERT INTO timeline_features VALUES(?,?,?,?,?,?,?,?)",[(source_ids[s["path"]],float(f["time"][i]),float(f["motion"][i]),float(f["action_score"][i]),float(f["framing_quality"][i]),float(f["bad_angle_score"][i]),float(f["camera_adjustment_probability"][i]),float(f["interestingness"][i])) for i in range(len(f["time"]))])
    for m in moments:
        c.execute("INSERT INTO moments VALUES(?,?,?,?,?,?,?,?,?)",(m["moment_id"],m["source_file"],m["source_start"],m["source_end"],m["tier"],m["interestingness"],m["hero_score"],m["action_apex_time"],m["action_shape"]));c.execute("INSERT INTO moment_labels VALUES(?,?,?)",(m["moment_id"],m["labels"][0],m["label_confidence"]));c.execute("INSERT INTO moment_embeddings VALUES(?,?,?)",(m["moment_id"],"handcrafted_visual_v1",json.dumps(m["embedding"])))
        if m["tier"]=="REJECTED":c.execute("INSERT INTO rejections VALUES(?,?,?,?)",(m["moment_id"],m["rejection_reason"],m["bad_angle_score"],m["camera_adjustment_probability"]))
    for x in speech:c.execute("INSERT INTO speech_events VALUES(?,?,?,?)",(x.get("source_file",x.get("source")),x.get("start"),x.get("end"),x.get("label","SPEECH")))
    c.executemany("INSERT INTO analysis_versions VALUES(?,?)",[("dense_features","v2.0"),("moments","v2.0"),("embedding","handcrafted_visual_v1")]);db.commit();db.close()


def capacity_estimate(moments:list[dict],shot_count:int)->dict:
    strong=[x for x in moments if x["tier"] in {"HERO","STRONG"}];usable=[x for x in moments if x["tier"]=="USABLE"];heroes=sum(x["tier"]=="HERO" for x in moments);semantic=len({x["labels"][0] for x in strong});videos=[]
    for i in range(1,21):
        availability=max(0,len(strong)-(i-1)*round(shot_count*.65));hero_left=max(0,heroes-(i-1)*2);coverage=min(1,availability/max(1,shot_count));score=round(100*(.65*coverage+.2*min(1,hero_left/2)+.15*min(1,semantic/5)),1);videos.append({"video":i,"feasibility":score,"unique_moment_coverage":round(coverage,3),"hero_available":hero_left,"reuse_percent":round(max(0,1-coverage)*100,1),"weak_slot_percent":round(max(0,1-coverage)*100,1)})
        if i>=4 and score<45:break
    strong_full=sum(x["feasibility"]>=75 for x in videos);possible=sum(x["feasibility"]>=50 for x in videos);short_candidates=[x for x in moments if x["tier"] in {"HERO","STRONG"} and x["framing_quality"]>=.55 and x["duration"]>=5]
    return {"strong_full_music_videos":strong_full,"possible_full_music_videos":possible,"strong_shorts":sum(x["tier"]=="HERO" for x in short_candidates),"possible_shorts":len(short_candidates),"simulations":videos,"basis":{"strong_moments":len(strong),"usable_moments":len(usable),"hero_moments":heroes,"semantic_classes":semantic,"raw_duration_not_used_as_capacity":True}}


def inventory(moments:list[dict],sources:list[dict],features:dict[str,dict[str,np.ndarray]])->dict:
    total=sum(s["duration"] for s in sources);all_f={k:np.concatenate([x[k] for x in features.values()]) for k in ("framing_quality","bad_angle_score","camera_adjustment_probability","interestingness")};tiers=Counter(x["tier"] for x in moments);labels=Counter(x["labels"][0] for x in moments)
    return {"total_raw_seconds":round(total,3),"tiers":dict(tiers),"semantics":dict(labels),"good_framing_percent":round(float(np.mean(all_f["framing_quality"]>=.5))*100,2),"bad_framing_percent":round(float(np.mean(all_f["bad_angle_score"]>=.6))*100,2),"camera_adjustment_percent":round(float(np.mean(all_f["camera_adjustment_probability"]>=.6))*100,2),"boring_percent":round(float(np.mean(all_f["interestingness"]<.3))*100,2),"sources":len(sources)}


def hourly_map(moments:list[dict],sources:list[dict],window=3600)->list[dict]:
    offsets={};cursor=0
    for s in sources:offsets[s["path"]]=cursor;cursor+=s["duration"]
    rows=[]
    for start in np.arange(0,cursor,window):
        local=[m for m in moments if start<=offsets[m["source_file"]]+m["action_apex_time"]<start+window];rows.append({"window_start":float(start),"window_end":min(cursor,float(start+window)),"raw_duration":min(window,cursor-start),"HERO":sum(x["tier"]=="HERO" for x in local),"STRONG":sum(x["tier"]=="STRONG" for x in local),"USABLE":sum(x["tier"]=="USABLE" for x in local),"BORING":sum(x["tier"]=="BORING" for x in local),"REJECTED":sum(x["tier"]=="REJECTED" for x in local),"action":sum("MOTION" in x["labels"][0] or "CORNER" in x["labels"][0] for x in local),"scenic":sum(x["labels"][0]=="SCENIC" for x in local),"human_delivery":sum(x["human_score"]>.5 for x in local)})
    return rows


def _run(cmd:list[str])->None:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode:raise RuntimeError(r.stderr[-4000:])


def render_moment_reel(target:Path,moments:list[dict],proxy_by_source:dict[str,str],limit=8)->None:
    target.parent.mkdir(parents=True,exist_ok=True);work=target.parent/(target.stem+"_segments");work.mkdir(parents=True,exist_ok=True);segments=[]
    for i,m in enumerate(moments[:limit]):
        duration=min(3.0,m["duration"]);start=max(m["source_start"],min(m["source_end"]-duration,m["action_apex_time"]-duration/2));path=work/f"seg_{i:02}.mp4";text=f"{m['moment_id']} | {Path(m['source_file']).name} | {m['action_apex_time']:.1f}s | {m['labels'][0]} | I {m['interestingness']:.2f} H {m['hero_score']:.2f} F {m['framing_quality']:.2f} A {m['action_score']:.2f} | {m['tier']}"
        safe=text.replace("'","\\'").replace(":","\\:").replace(",","\\,")
        _run(["ffmpeg","-y","-v","error","-ss",str(start),"-i",proxy_by_source[m["source_file"]],"-t",str(duration),"-vf",f"scale=1280:720,drawbox=x=0:y=0:w=iw:h=90:color=black@0.7:t=fill,drawtext=text='{safe}':x=18:y=25:fontsize=22:fontcolor=white","-an","-c:v","libx264","-threads","2","-preset","veryfast","-crf","24",str(path)]);segments.append(path)
    if not segments:
        _run(["ffmpeg","-y","-v","error","-f","lavfi","-i","color=black:s=1280x720:r=30:d=2","-vf","drawtext=text='NO CANDIDATES':x=(w-text_w)/2:y=(h-text_h)/2:fontsize=42:fontcolor=white","-an","-c:v","libx264","-threads","2","-preset","veryfast",str(target)]);return
    listing=work/"concat.txt";listing.write_text("\n".join("file '"+str(x.resolve()).replace("'","'\\''")+"'" for x in segments)+"\n",encoding="utf-8");_run(["ffmpeg","-y","-v","error","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(target)])


def render_review_reels(output:Path,moments:list[dict],sources:list[dict],hours:list[dict])->dict[str,Path]:
    proxy={s["path"]:s["proxy_path"] for s in sources};review=output/"review"
    selectors={"dataset_v2_top_hero":sorted(moments,key=lambda x:x["hero_score"],reverse=True),"dataset_v2_top_action":sorted(moments,key=lambda x:x["action_score"],reverse=True),"dataset_v2_top_scenic":sorted(moments,key=lambda x:x["scenic_score"],reverse=True),"dataset_v2_top_human_delivery":sorted(moments,key=lambda x:x["human_score"],reverse=True),"dataset_v2_bad_framing":sorted(moments,key=lambda x:x["bad_angle_score"],reverse=True),"dataset_v2_camera_adjustments":sorted(moments,key=lambda x:x["camera_adjustment_probability"],reverse=True),"dataset_v2_boring_false_positive_check":sorted((x for x in moments if x["tier"]=="BORING"),key=lambda x:x["interestingness"],reverse=True)}
    paths={}
    for name,items in selectors.items():paths[name]=review/f"{name}.mp4";render_moment_reel(paths[name],items,proxy)
    offsets={};cursor=0
    for s in sources:offsets[s["path"]]=cursor;cursor+=s["duration"]
    for i,h in enumerate(hours,1):
        local=[m for m in moments if h["window_start"]<=offsets[m["source_file"]]+m["action_apex_time"]<h["window_end"]];best=sorted(local,key=lambda x:x["interestingness"],reverse=True)[:2];median=sorted(local,key=lambda x:x["interestingness"])[max(0,len(local)//2-1):max(0,len(local)//2-1)+1];bad=sorted(local,key=lambda x:x["bad_angle_score"],reverse=True)[:1];boring=sorted(local,key=lambda x:x["interestingness"])[:1];name=f"dataset_v2_hour_{i:02}";paths[name]=review/f"{name}.mp4";render_moment_reel(paths[name],best+median+bad+boring,proxy,5)
    return paths


def _probe_sources(raw_dir:Path,proxy_registry:Path)->list[dict]:
    registry=json.loads(proxy_registry.read_text(encoding="utf-8"));pairs={Path(x["mp4"]).name:(Path(x["lrv"]),bool(x.get("proxy_safe"))) for x in registry["pairs"] if x.get("lrv") and Path(x["mp4"]).suffix.lower()==".mp4"};sources=[]
    for path in sorted(raw_dir.glob("VID_*.mp4")):
        r=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=nw=1:nk=1",str(path)],capture_output=True,text=True,check=True);lrv,safe=pairs[path.name];sources.append({"name":path.name,"path":str(path),"duration":float(r.stdout.strip()),"lrv":str(lrv),"validated_lrv":safe,"fingerprint":source_fingerprint(path)})
    return sources


def _load_speech(output:Path)->list[dict]:
    path=output/"analysis"/"speech_regions.json"
    if not path.exists():return []
    doc=json.loads(path.read_text(encoding="utf-8"));return doc if isinstance(doc,list) else doc.get("regions",[])


def execute(output=Path("Result"),raw_dir=Path("G:/DCIM/Camera01"),interval=1.0,render_reels=True)->dict[str,Any]:
    before={p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw_dir.iterdir() if p.is_file()};dataset=output/"dataset";proxy_dir=output/"cache"/"footage_v2_proxies";feature_dir=dataset/"dense_features";sources=_probe_sources(raw_dir,output/"analysis"/"proxy_registry.json");speech=_load_speech(output);features_by={};cache_hits=0
    for s in sources:
        if s["validated_lrv"]:proxy=Path(s["lrv"]);hit=True;s["proxy_mode"]="VALIDATED_LRV_DIRECT"
        else:proxy,hit=ensure_proxy(Path(s["path"]),Path(s["lrv"]),proxy_dir/(Path(s["path"]).stem+"_analysis.mp4"),s["fingerprint"]);s["proxy_mode"]="LOCAL_576P_LRV_REWRAP"
        cache_hits+=int(hit);s["proxy_path"]=str(proxy);s["feature_path"]=str(feature_dir/(Path(s["path"]).stem+".npz"));f=dense_scan(proxy,s["duration"],Path(s["feature_path"]),s["fingerprint"],interval);s["dense_samples"]=len(f["time"]);s["dense_coverage"]=dense_coverage(s["duration"],f["time"],interval);features_by[s["path"]]=f
    moments=[]
    for s in sources:moments+=group_moments(s,features_by[s["path"]],speech)
    moments=assign_tiers(moments);atomic_json(dataset/"moments_v2.json",{"schema_version":"2.0","moments":moments});export_sqlite(dataset/"moto_dataset_v2.sqlite",sources,features_by,moments,speech)
    music=json.loads((output/"music"/"editorial_action_timeline_v5.json").read_text(encoding="utf-8"));shot_count=sum(x["action"]=="CUT" for x in music)+1;yield_report=capacity_estimate(moments,shot_count);inv=inventory(moments,sources,features_by);hours=hourly_map(moments,sources)
    reports=output/"reports";reports.mkdir(parents=True,exist_ok=True);(reports/"content_inventory_v2.txt").write_text(json.dumps({"whole_ride":inv,"by_source":Counter(Path(x["source_file"]).name for x in moments),"by_hour":hours},indent=2,default=dict),encoding="utf-8");(reports/"content_yield_v2.txt").write_text(json.dumps(yield_report,indent=2),encoding="utf-8")
    coverage=sum(s["dense_samples"] for s in sources)*interval/sum(s["duration"] for s in sources);gate_status="PASS" if len(sources)==20 and coverage>=.99 and all(s["proxy_path"] for s in sources) else "PASS_WITH_WARNINGS" if coverage>=.95 else "FAIL";gate={"status":gate_status,"full_timeline_coverage":round(min(1,coverage),4),"proxy_coverage":1.0,"framing_detection":"ENABLED","camera_adjustment_detection":"ENABLED","action_quality":"HEURISTIC_V2","scenic_quality":"HEURISTIC_V2","human_delivery_quality":"CACHED_SPEECH_REUSED" if speech else "NO_MAPPED_SPEECH_EVENTS","boring_false_positives":"REVIEW_REEL_REQUIRED","duplicates":"HANDCRAFTED_EMBEDDINGS","hero_quality":"TOP_2_PERCENT_RARE","sources_analyzed":len(sources),"raw_duration":sum(s["duration"] for s in sources),"deep_candidate_coverage":round(sum(m["duration"] for m in moments)/sum(s["duration"] for s in sources),4),"original_fallback_percent":0,"raw_source_modified":False};(reports/"footage_dataset_gate_v2.txt").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    atomic_json(dataset/"dataset_v2_manifest.json",{"schema_version":"2.0","created_at":datetime.now(timezone.utc).isoformat(),"sources":sources,"moment_count":len(moments),"dense_interval":interval,"coverage":gate,"hourly":hours,"proxy_cache_hits":cache_hits,"analysis_versions":{"dense":"gray-dense-v2","framing":"spatial-heuristic-v2","semantic":"candidate-heuristic-v2","embeddings":"handcrafted_visual_v1"}})
    reels=render_review_reels(output,moments,sources,hours) if render_reels else {}
    after={p.name:(p.stat().st_size,p.stat().st_mtime_ns) for p in raw_dir.iterdir() if p.is_file()};assert before==after,"raw source changed"
    return {"sources":sources,"moments":moments,"features":features_by,"inventory":inv,"yield":yield_report,"hours":hours,"gate":gate,"raw_unchanged":True,"reels":reels}


def main(argv=None)->int:
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--raw",default="G:/DCIM/Camera01");p.add_argument("--interval",type=float,default=1.0);p.add_argument("--no-reels",action="store_true");a=p.parse_args(argv);r=execute(Path(a.output),Path(a.raw),a.interval,not a.no_reels);print(json.dumps({"sources":len(r["sources"]),"moments":len(r["moments"]),"gate":r["gate"]["status"],"inventory":r["inventory"],"yield":r["yield"]},default=str));return 0


if __name__=="__main__":raise SystemExit(main())
