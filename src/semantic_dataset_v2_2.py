from __future__ import annotations

import argparse,copy,json,sqlite3,subprocess,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN

from .benchmark_florence2 import extract
from .deep_semantic_dataset_v2_1 import jsonable,pack_times,simulate_assignments
from .florence_semantic_provider import DinoV2EmbeddingProvider,Florence2SemanticProvider,semantic_conflict
from .io_utils import atomic_json
from .temporal_adjudicator_v2 import adjudicate_temporal_actions,classify_human,scenic_score,semantic_bad_angle,short_hook_score


def select_deep(moments:list[dict])->set[str]:
    ids={m["moment_id"] for m in moments if m["tier"] in {"HERO","STRONG","REJECTED"} or m["human_score"]>.4 or m["framing_v2"]["semantic_bad_angle_score"]>.55}
    ids|={m["moment_id"] for m in sorted((x for x in moments if x["tier"]=="USABLE"),key=lambda x:x["interestingness_v2_1"],reverse=True)[:220]}
    suspicious=sorted(moments,key=lambda x:max(x["bad_angle_score"],x["camera_adjustment_probability"]),reverse=True)[:100];ids|={x["moment_id"] for x in suspicious}
    boring=[x for x in moments if x["tier"]=="BORING"]
    if boring:ids|={boring[i]["moment_id"] for i in np.linspace(0,len(boring)-1,min(18,len(boring)),dtype=int)}
    # The v2.2 contract explicitly requires re-adjudicating every old temporal
    # positive, plus all human/scenic candidates.  Do not let a tier threshold
    # accidentally omit one of those audits.
    required_prefixes=("OVERTAKE","LANE_SPLIT","CORNER","SCENIC","HUMAN")
    ids|={m["moment_id"] for m in moments if m["deep_semantics"]["primary_label"].startswith(required_prefixes)}
    return ids


def embedding_benchmark(moments:list[dict])->dict:
    """Compare separation of known old duplicate groups with unrelated pairs."""
    old=np.asarray([m["embedding_v2_1"] for m in moments],dtype=np.float32)
    new=np.asarray([m["embedding_v2_2"] for m in moments],dtype=np.float32)
    groups=defaultdict(list)
    for i,m in enumerate(moments):groups[m["duplicate_cluster_id"]].append(i)
    same=[(v[0],v[1]) for v in groups.values() if len(v)>1][:100]
    different=[]
    for i in range(min(100,len(moments)//2)):
        a=i;b=len(moments)-1-i
        if moments[a]["duplicate_cluster_id"]!=moments[b]["duplicate_cluster_id"]:different.append((a,b))
    def stats(matrix):
        sim=lambda p:float(np.dot(matrix[p[0]],matrix[p[1]])/(np.linalg.norm(matrix[p[0]])*np.linalg.norm(matrix[p[1]])+1e-8))
        same_mean=float(np.mean([sim(p) for p in same])) if same else 0.
        diff_mean=float(np.mean([sim(p) for p in different])) if different else 0.
        return {"same_group_similarity":round(same_mean,4),"different_group_similarity":round(diff_mean,4),"separation":round(same_mean-diff_mean,4)}
    old_stats=stats(old);new_stats=stats(new)
    return {"method":"deterministic old-cluster positive pairs vs cross-cluster pairs","same_pairs":len(same),"different_pairs":len(different),"resnet18":old_stats,"dinov2_small":new_stats,"selected":"facebook/dinov2-small" if new_stats["separation"]>old_stats["separation"] else "resnet18-fallback","license":"Apache-2.0"}


def simulate_assignments_v2_2(moments:list[dict],shot_count:int,max_videos=15)->dict:
    pool=[m for m in moments if m["tier_v2_2"] not in {"REJECTED","BORING"}];global_use=Counter();rows=[]
    for video in range(1,max_videos+1):
        chosen=[];local_ids=set();clusters=Counter();sources=Counter();labels=Counter();semantic_fits=[];visual_fits=[]
        for slot in range(shot_count):
            target="ACTION" if slot%3==0 else "SCENIC" if slot%5==0 else "VARIETY"
            def components(m):
                action=m["semantic_action_v2_2"];clear=action["label"] not in {"NO_CLEAR_ACTION","GENERIC_ROAD_ACTION"};semantic=(action["confidence"] if clear else .15*action["confidence"])
                if target=="SCENIC":semantic=max(semantic,m["scenic_v2_2"]["confidence"])
                elif target=="VARIETY":semantic=max(semantic,m["human_event_v2_2"]["confidence"]*.8,m["scenic_v2_2"]["confidence"]*.7)
                visual=.55*m["framing_v2"]["framing_quality_v2"]+.45*m["technical_quality"]
                penalty=.18*global_use[m["moment_id"]]+.14*clusters[m["duplicate_cluster_v2_2"]]+.08*sources[m["source_file"]]
                if chosen and chosen[-1]["source_file"]==m["source_file"]:penalty+=.16
                return semantic,visual,.52*semantic+.34*visual+.14*m["interestingness_v2_2"]-penalty
            available=[m for m in pool if m["moment_id"] not in local_ids]
            if not available:break
            best=max(available,key=lambda m:components(m)[2]);sem,vis,_=components(best);chosen.append(best);local_ids.add(best["moment_id"]);global_use[best["moment_id"]]+=1;clusters[best["duplicate_cluster_v2_2"]]+=1;sources[best["source_file"]]+=1;labels[best["semantic_action_v2_2"]["label"]]+=1;semantic_fits.append(sem);visual_fits.append(vis)
        coverage=len(chosen)/max(1,shot_count);weak=sum(m["tier_v2_2"]=="USABLE" for m in chosen)/max(1,len(chosen));hero=sum(m["tier_v2_2"]=="HERO" for m in chosen)/max(1,len(chosen));dup_reuse=1-len({m["duplicate_cluster_v2_2"] for m in chosen})/max(1,len(chosen));adj=sum(chosen[i]["source_file"]==chosen[i-1]["source_file"] for i in range(1,len(chosen)))/max(1,len(chosen)-1);reuse=sum(global_use[m["moment_id"]]>1 for m in chosen)/max(1,len(chosen));sem=float(np.mean(semantic_fits));vis=float(np.mean(visual_fits));quality=100*(.3*coverage+.25*sem+.2*vis+.1*(1-weak)+.05*hero+.05*(1-dup_reuse)+.05*(1-adj))
        row={"video":video,"slot_coverage_percent":round(100*coverage,1),"weak_assignment_percent":round(100*weak,1),"mean_semantic_fit":round(sem,3),"mean_visual_fit":round(vis,3),"hero_coverage_percent":round(100*hero,1),"semantic_diversity":len(labels),"visual_cluster_diversity":len(clusters),"duplicate_reuse_percent":round(100*dup_reuse,1),"previous_video_reuse_percent":round(100*reuse,1),"same_source_adjacency_percent":round(100*adj,1),"source_diversity":len(sources),"quality":round(quality,1),"assignments":[m["moment_id"] for m in chosen]};rows.append(row)
        if video>=3 and (quality<55 or weak>.65 or reuse>.55):break
    strong=sum(r["quality"]>=72 and r["weak_assignment_percent"]<=35 and r["previous_video_reuse_percent"]<=30 for r in rows);possible=sum(r["quality"]>=60 and r["weak_assignment_percent"]<=55 and r["previous_video_reuse_percent"]<=45 for r in rows)
    return {"strong_full_music_videos":strong,"possible_full_music_videos":possible,"simulations":rows,"method":"v2.2 greedy global assignment against frozen v5 slots; semantic/visual fit with previous-video, duplicate-cluster, source and adjacency penalties; stop on quality collapse"}


def _run(cmd:list[str])->None:
    done=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if done.returncode:raise RuntimeError(done.stderr[-4000:])


def render_semantic_reel(target:Path,items:list[dict],path_by:dict[str,Path],limit:int)->None:
    target.parent.mkdir(parents=True,exist_ok=True);work=target.parent/(target.stem+"_segments");work.mkdir(parents=True,exist_ok=True);segments=[]
    for i,m in enumerate(items[:limit]):
        duration=min(3.,float(m["source_end"]-m["source_start"]));start=max(float(m["source_start"]),min(float(m["source_end"])-duration,float(m["semantic_event_apex"])-duration/2));old=m["deep_semantics"]["primary_label"];new=m["semantic_action_v2_2"];ev=",".join(new.get("evidence",[])[:3]) or "no-cross-evidence";label=f"{m['moment_id']} | {old} -> {new['label']} {new['confidence']:.2f} | {m['tier_v2_1']} -> {m['tier_v2_2']} | {ev}";safe=label.replace("'","\\'").replace(":","\\:").replace(",","\\,");seg=work/f"seg_{i:03}.mp4"
        _run(["ffmpeg","-y","-v","error","-ss",str(start),"-i",str(path_by[m["source_file"]]),"-t",str(duration),"-vf",f"scale=1280:720,drawbox=x=0:y=0:w=iw:h=90:color=black@0.72:t=fill,drawtext=text='{safe}':x=15:y=27:fontsize=19:fontcolor=white","-an","-c:v","libx264","-threads","2","-preset","veryfast","-crf","24",str(seg)]);segments.append(seg)
    if not segments:return
    listing=work/"concat.txt";listing.write_text("\n".join("file '"+str(x.resolve()).replace("'","'\\''")+"'" for x in segments)+"\n",encoding="utf8")
    _run(["ffmpeg","-y","-v","error","-f","concat","-safe","0","-i",str(listing),"-c","copy",str(target)])


def render_qa_reels(output:Path,moments:list[dict],path_by:dict[str,Path])->list[str]:
    review=output/"review";action=lambda m:m["semantic_action_v2_2"]
    def category(label):
        positives=sorted((m for m in moments if action(m)["label"]==label),key=lambda m:action(m)["confidence"],reverse=True)
        rejected=sorted((m for m in moments if m["deep_semantics"]["primary_label"].startswith(label.replace("_LIKE","")) and action(m)["label"]!=label),key=lambda m:action(m)["confidence"],reverse=True)
        negatives=sorted((m for m in moments if action(m)["label"]!=label),key=lambda m:m["moment_id"])[::max(1,len(moments)//8)][:4]
        return positives[:5]+positives[-3:]+rejected[:4]+negatives
    selectors={"dataset_v2_2_overtake_qa":category("OVERTAKE_LIKE"),"dataset_v2_2_lane_split_qa":category("LANE_SPLIT_LIKE"),"dataset_v2_2_corner_qa":category("CORNER_LIKE"),"dataset_v2_2_scenic_qa":sorted(moments,key=lambda m:m["scenic_v2_2"]["confidence"],reverse=True)[:12],"dataset_v2_2_human_qa":sorted(moments,key=lambda m:m["human_event_v2_2"]["confidence"],reverse=True)[:12],"dataset_v2_2_bad_angle_qa":sorted(moments,key=lambda m:m["semantic_bad_angle_score_v2"],reverse=True)[:12]}
    paths=[]
    gold=[]
    for name in ("HERO","STRONG","USABLE","BORING","REJECTED"):gold+=sorted((m for m in moments if m["tier_v2_2"]==name),key=lambda m:m["interestingness_v2_2"],reverse=True)[:12]
    selectors["dataset_v2_2_semantic_gold_review"]=gold
    for name,items in selectors.items():target=review/(name+".mp4");render_semantic_reel(target,items,path_by,60 if name.endswith("gold_review") else 16);paths.append(str(target))
    return paths


def _event_bounds(m:dict,action:dict)->tuple[float,float,float]:
    apex=float(m["action_apex_time"]);span=float(m["source_end"]-m["source_start"]);strength=action["confidence"];before=min(span*.5,2.5+2*strength);after=min(span*.5,2.8+2*strength);return round(max(m["source_start"],apex-before),3),round(apex,3),round(min(m["source_end"],apex+after),3)


def hints(m:dict)->list[dict]:
    rows=[];start,apex,end=m["semantic_event_start"],m["semantic_event_apex"],m["semantic_event_end"]
    for duration in (1.,1.5,2.,2.5,3.,3.5,4.):
        if duration>end-start:continue
        a=max(start,min(end-duration,apex-duration*.52));rows.append({"duration":duration,"start":round(a,3),"end":round(a+duration,3),"score":round(m["interestingness_v2_2"],4),"apex_position":round((apex-a)/duration,4),"action_shape":m["action_shape"],"framing":m["framing_v2"]["framing_quality_v2"],"semantics":m["semantic_action_v2_2"]["label"]})
    return rows


def tier(m:dict)->None:
    old_tier=m["tier"];action=m["semantic_action_v2_2"];human=m["human_event_v2_2"];scenic=m["scenic_v2_2"];framing=m["framing_v2"]["framing_quality_v2"];bad=m["semantic_bad_angle_score_v2"];adjust=m["camera_adjustment_confidence_v2"];duplicate=m.get("duplicate_penalty_v2_2",0);event=max(action["confidence"] if action["label"] not in {"NO_CLEAR_ACTION","GENERIC_ROAD_ACTION"} else 0,human["confidence"] if human["label"] not in {"WAITING","NO_CLEAR_HUMAN_EVENT"} else 0,scenic["confidence"]);interest=max(0,min(1,.28*event+.2*framing+.13*m["novelty"]+.1*m["rarity"]+.12*m["technical_quality"]+.07*m["interestingness_v2_1"]+.1*(1-m["semantic_conflict"])-.22*bad-.18*adjust-.16*duplicate));hero=.4*event+.2*framing+.15*m["rarity"]+.15*m["technical_quality"]+.1*m["novelty"]-.2*duplicate-.2*bad
    reason=None
    if m["darkness"]>.94:result="REJECTED";reason="BLACK_FRAME"
    elif m["blur"]>.94:result="REJECTED";reason="SEVERE_BLUR"
    elif bad>.78:result="REJECTED";reason="BAD_CAMERA_ANGLE"
    elif adjust>.82:result="REJECTED";reason="CAMERA_ADJUSTMENT"
    elif hero>=.75 and event>=.76 and framing>=.58 and m["technical_quality"]>=.58:result="HERO"
    elif interest>=.58 and event>=.62 and framing>=.44:result="STRONG"
    elif interest<.27:result="BORING"
    else:result="USABLE"
    m.update(interestingness_v2_2=round(interest,4),hero_score_v2_2=round(hero,4),tier_v2_1=old_tier,tier_v2_2=result,tier=result,tier_change_reason=reason or ("SEMANTIC_RECALIBRATION" if result!=old_tier else "UNCHANGED"),rejection_reason_v2_2=reason)
    m["short_hook_score"]=short_hook_score(event,m["novelty"],framing,m["rarity"],1.,interest,duplicate,action["label"])


def export_db(path:Path,sources:list[dict],moments:list[dict],versions:dict)->None:
    if path.exists():path.unlink()
    db=sqlite3.connect(path);c=db.cursor();c.executescript("""CREATE TABLE sources(source_file TEXT PRIMARY KEY,analysis_path TEXT,duration REAL);CREATE TABLE moments(moment_id TEXT PRIMARY KEY,source_file TEXT,start REAL,apex REAL,end REAL,tier_v2_1 TEXT,tier_v2_2 TEXT,status TEXT,interestingness REAL,hero REAL,short_hook REAL);CREATE TABLE frame_semantics(moment_id TEXT,timestamp REAL,caption TEXT,objects_json TEXT,scene_tags_json TEXT);CREATE TABLE temporal_actions(moment_id TEXT,label TEXT,confidence REAL,evidence_json TEXT);CREATE TABLE human_events(moment_id TEXT,label TEXT,confidence REAL,evidence_json TEXT);CREATE TABLE scenic_scores(moment_id TEXT,confidence REAL,evidence_json TEXT);CREATE TABLE framing_scores(moment_id TEXT,bad_angle REAL,camera_adjustment REAL);CREATE TABLE moment_embeddings(moment_id TEXT,provider TEXT,embedding_json TEXT,cluster_id TEXT);CREATE TABLE rejections(moment_id TEXT,reason TEXT);CREATE TABLE analysis_versions(component TEXT PRIMARY KEY,version TEXT);""")
    c.executemany("INSERT INTO sources VALUES(?,?,?)",[(s["path"],s["analysis_path_v2_2"],s["duration"]) for s in sources])
    for m in moments:
        c.execute("INSERT INTO moments VALUES(?,?,?,?,?,?,?,?,?,?,?)",(m["moment_id"],m["source_file"],m["semantic_event_start"],m["semantic_event_apex"],m["semantic_event_end"],m["tier_v2_1"],m["tier_v2_2"],m["semantic_analysis_status"],m["interestingness_v2_2"],m["hero_score_v2_2"],m["short_hook_score"]));
        for f in m.get("frame_semantics",[]):c.execute("INSERT INTO frame_semantics VALUES(?,?,?,?,?)",(m["moment_id"],f["timestamp"],f["caption"],json.dumps(f["objects"]),json.dumps(f["scene_tags"])))
        c.execute("INSERT INTO temporal_actions VALUES(?,?,?,?)",(m["moment_id"],m["semantic_action_v2_2"]["label"],m["semantic_action_v2_2"]["confidence"],json.dumps(m["semantic_action_v2_2"])));c.execute("INSERT INTO human_events VALUES(?,?,?,?)",(m["moment_id"],m["human_event_v2_2"]["label"],m["human_event_v2_2"]["confidence"],json.dumps(m["human_event_v2_2"])));c.execute("INSERT INTO scenic_scores VALUES(?,?,?)",(m["moment_id"],m["scenic_v2_2"]["confidence"],json.dumps(m["scenic_v2_2"])));c.execute("INSERT INTO framing_scores VALUES(?,?,?)",(m["moment_id"],m["semantic_bad_angle_score_v2"],m["camera_adjustment_confidence_v2"]));c.execute("INSERT INTO moment_embeddings VALUES(?,?,?,?)",(m["moment_id"],m["embedding_provider_v2_2"],json.dumps(m["embedding_v2_2"]),m["duplicate_cluster_v2_2"]));
        if m["tier"]=="REJECTED":c.execute("INSERT INTO rejections VALUES(?,?)",(m["moment_id"],m["rejection_reason_v2_2"]))
    c.executemany("INSERT INTO analysis_versions VALUES(?,?)",versions.items());db.commit();db.close()


def run(output=Path("Result"),raw=Path(r"H:\Видосы с байка"),limit:int|None=None)->dict:
    started=time.time();dataset=output/"dataset";old=json.loads((dataset/"moments_v2_1.json").read_text(encoding="utf8"))["moments"];manifest=json.loads((dataset/"dataset_v2_manifest.json").read_text(encoding="utf8"));sources=manifest["sources"]
    for s in sources:s["analysis_path_v2_2"]=str(raw/Path(s["lrv"]).name)
    path_by={s["path"]:Path(s["analysis_path_v2_2"]) for s in sources};before={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in raw.iterdir() if p.is_file()};deep=select_deep(old);provider=Florence2SemanticProvider();embedder=DinoV2EmbeddingProvider();root=dataset/"v2_2";cache=root/"florence_cache";emb_cache=root/"embedding_cache";cache.mkdir(parents=True,exist_ok=True);emb_cache.mkdir(parents=True,exist_ok=True);moments=[]
    selected_count=0
    for i,base in enumerate(old,1):
        m=copy.deepcopy(base);is_deep=m["moment_id"] in deep and (limit is None or selected_count<limit);times=pack_times(m)[:6];frames=extract(path_by[m["source_file"]],times);semantic_path=cache/(m["moment_id"]+".semantic-v3.json")
        if is_deep:
            selected_count+=1
            if semantic_path.exists():sem=json.loads(semantic_path.read_text(encoding="utf8"))["frames"]
            else:sem=[provider.observe(image,t).__dict__ for image,t in zip(frames,times)];atomic_json(semantic_path,{"provider":provider.model_id,"frames":sem})
            status="DEEP_ANALYZED"
        else:sem=[];status="LOW_PRIORITY_NOT_DEEP"
        ep=emb_cache/(m["moment_id"]+".dinov2.npy")
        if ep.exists():embedding=np.load(ep)
        else:embedding=embedder.embed(frames);np.save(ep,embedding)
        if sem:action=adjudicate_temporal_actions(sem,m["flow_evidence"],m["deep_semantics"]);human=classify_human(sem,m["human_score"]>.4);scenic=scenic_score(sem,m["framing_v2"]["framing_quality_v2"],m["novelty"]);conflict=semantic_conflict(sem)
        else:action={"label":"NO_CLEAR_ACTION","confidence":.2,"scores":{},"evidence":[],"semantic_evidence_sources":["low_priority"],"caption_is_not_truth":True};human={"label":"NO_CLEAR_HUMAN_EVENT","confidence":.1,"speech_alone_not_handoff":True};scenic={"confidence":.2,"generic_clean_road":True};conflict=.5
        bad=semantic_bad_angle(m["framing_v2"]["road_ahead_fraction"],m["framing_v2"]["motorcycle_fraction"]+m["framing_v2"]["ground_near_fraction"],m["bad_angle_score"]);adjust=max(m["deep_semantics"]["camera_adjustment"]["confidence"],m["camera_adjustment_probability"]*.7)
        m.update(frame_semantics=sem,semantic_analysis_status=status,semantic_action_v2_2=action,human_event_v2_2=human,scenic_v2_2=scenic,semantic_conflict=conflict,semantic_bad_angle_score_v2=bad,camera_adjustment_confidence_v2=round(adjust,4),embedding_v2_2=embedding.round(7).tolist(),embedding_provider_v2_2=embedder.model_id);moments.append(jsonable(m))
        if i%25==0:print(f"v2.2 {i}/808 deep {selected_count} cache {sum((cache/(x['moment_id']+'.semantic-v3.json')).exists() for x in old)}",flush=True)
    matrix=np.asarray([m["embedding_v2_2"] for m in moments]);clusters=DBSCAN(eps=.08,min_samples=2,metric="cosine").fit_predict(matrix);counts=Counter(int(x) for x in clusters if x>=0)
    for i,m in enumerate(moments):
        label=int(clusters[i]);m["duplicate_cluster_v2_2"]=f"dino_{label:04d}" if label>=0 else f"unique_{i:04d}";m["duplicate_penalty_v2_2"]=round(min(.6,max(0,counts[label]-2)*.04),3) if label>=0 else 0
    deep_by_cluster={m["duplicate_cluster_v2_2"]:m for m in moments if m["semantic_analysis_status"]=="DEEP_ANALYZED"}
    for m in moments:
        if m["semantic_analysis_status"]=="LOW_PRIORITY_NOT_DEEP" and m["duplicate_cluster_v2_2"] in deep_by_cluster:
            peer=deep_by_cluster[m["duplicate_cluster_v2_2"]];m["semantic_action_v2_2"]={**peer["semantic_action_v2_2"],"confidence":round(peer["semantic_action_v2_2"]["confidence"]*.72,4),"inferred_from":peer["moment_id"]};m["human_event_v2_2"]={**peer["human_event_v2_2"],"confidence":round(peer["human_event_v2_2"]["confidence"]*.65,4)};m["scenic_v2_2"]={**peer["scenic_v2_2"],"confidence":round(peer["scenic_v2_2"]["confidence"]*.7,4)};m["semantic_analysis_status"]="INFERRED_FROM_CLUSTER"
        tier(m);m["semantic_event_start"],m["semantic_event_apex"],m["semantic_event_end"]=_event_bounds(m,m["semantic_action_v2_2"]);m["subwindow_hints_v2"]=hints(m);m["labels_v2_1"]=m["labels"];m["labels"]=[m["semantic_action_v2_2"]["label"]]
    versions={"dataset":"2.2","florence":provider.model_id,"embedding":embedder.model_id,"temporal_adjudicator":"deterministic-v2","flow":"preserved-farneback-v2.1"};atomic_json(dataset/"moments_v2_2.json",{"schema_version":"2.2","created_at":datetime.now(timezone.utc).isoformat(),"moments":moments});export_db(dataset/"moto_dataset_v2_2.sqlite",sources,moments,versions)
    embed_bench=embedding_benchmark(moments);(output/"reports"/"embedding_benchmark_v2_2.txt").write_text(json.dumps(embed_bench,indent=2),encoding="utf8")
    old_labels=Counter(x["deep_semantics"]["primary_label"] for x in old);new_labels=Counter(x["semantic_action_v2_2"]["label"] for x in moments);classes={}
    for name in set(old_labels)|set(new_labels):classes[name]={"old_count":old_labels[name],"confirmed":sum(name==m["deep_semantics"]["primary_label"]==m["semantic_action_v2_2"]["label"] for m in moments),"downgraded":sum(m["deep_semantics"]["primary_label"]==name!=m["semantic_action_v2_2"]["label"] for m in moments),"newly_discovered":sum(m["deep_semantics"]["primary_label"]!=name==m["semantic_action_v2_2"]["label"] for m in moments),"borderline":sum(m["semantic_action_v2_2"]["label"]==name and m["semantic_action_v2_2"]["confidence"]<.75 for m in moments),"final":new_labels[name]}
    reports=output/"reports";(reports/"semantic_reclassification_v2_2.txt").write_text(json.dumps(classes,indent=2),encoding="utf8");music=json.loads((output/"music"/"editorial_action_timeline_v5.json").read_text(encoding="utf8"));capacity=simulate_assignments_v2_2(moments,sum(x["action"]=="CUT" for x in music)+1);strong_shorts=sum(m["short_hook_score"]>=.72 and m["semantic_analysis_status"]=="DEEP_ANALYZED" for m in moments);possible_shorts=sum(m["short_hook_score"]>=.58 and m["semantic_analysis_status"]=="DEEP_ANALYZED" for m in moments);capacity.update(strong_shorts=strong_shorts,possible_shorts=possible_shorts);(reports/"content_yield_v2_2.txt").write_text(json.dumps(capacity,indent=2),encoding="utf8")
    reels=render_qa_reels(output,moments,path_by)
    audit={"old_92_overtakes_audited":sum(x["deep_semantics"]["primary_label"]=="OVERTAKE" and x["semantic_analysis_status"]=="DEEP_ANALYZED" for x in moments),"old_18_lane_split_audited":sum(x["deep_semantics"]["primary_label"]=="LANE_SPLIT" and x["semantic_analysis_status"]=="DEEP_ANALYZED" for x in moments),"old_11_corners_audited":sum(x["deep_semantics"]["primary_label"].startswith("CORNER") and x["semantic_analysis_status"]=="DEEP_ANALYZED" for x in moments),"old_39_rejections_audited":sum(x["tier_v2_1"]=="REJECTED" and x["semantic_analysis_status"]=="DEEP_ANALYZED" for x in moments),"deep":sum(x["semantic_analysis_status"]=="DEEP_ANALYZED" for x in moments),"inferred":sum(x["semantic_analysis_status"]=="INFERRED_FROM_CLUSTER" for x in moments),"low_priority":sum(x["semantic_analysis_status"]=="LOW_PRIORITY_NOT_DEEP" for x in moments),"tiers":Counter(x["tier"] for x in moments),"labels":new_labels,"old_duplicate_clusters":412,"new_duplicate_clusters":len({x["duplicate_cluster_v2_2"] for x in moments})};manifest22={"schema_version":"2.2","created_at":datetime.now(timezone.utc).isoformat(),"sources":sources,"versions":versions,"audit":audit,"capacity":capacity,"embedding_benchmark":embed_bench,"review_reels":reels,"stage_a_rerun":False,"v2_1_preserved":True,"raw_root":str(raw),"source_path_remap":{"manifest_root":"G:\\DCIM\\Camera01","mounted_read_only_input":str(raw)},"raw_unchanged":True,"performance":{"elapsed_seconds":round(time.time()-started,2),"peak_vram_mib":max(provider.peak_vram_mib,round(provider.torch.cuda.max_memory_allocated()/1048576,1))}};atomic_json(dataset/"dataset_v2_2_manifest.json",manifest22);after={str(p):(p.stat().st_size,p.stat().st_mtime_ns) for p in raw.iterdir() if p.is_file()};assert before==after,"raw source changed";return {"moments":moments,"manifest":manifest22,"sources":sources}


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("--output",default="Result");p.add_argument("--raw",default=r"H:\Видосы с байка");p.add_argument("--limit",type=int);a=p.parse_args(argv);r=run(Path(a.output),Path(a.raw),a.limit);print(json.dumps(r["manifest"],default=dict));return 0
if __name__=="__main__":raise SystemExit(main())
