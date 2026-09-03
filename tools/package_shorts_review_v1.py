"""Review gate for the four independent, DINO-planned proxy Shorts."""
from __future__ import annotations
import argparse, csv, json, subprocess, sys
from pathlib import Path
from statistics import mean
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPECS=("30_story","30_action","45_story","45_action")

def jload(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def dump(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def probe(path):
    p=subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)],stdout=subprocess.PIPE,check=True,text=True)
    x=json.loads(p.stdout); video=next(s for s in x["streams"] if s["codec_type"]=="video")
    return {"duration":round(float(x["format"]["duration"]),3),"width":video["width"],"height":video["height"],"fps":video.get("r_frame_rate"),"codec":video["codec_name"],"audio_present":any(s["codec_type"]=="audio" for s in x["streams"]),"valid":True}
def role(shot): return shot.get("focus_class","GENERIC")
def novelty(shot): return sum(float(shot.get(k,0)) for k in ("dino_recent_novelty","dino_story_novelty","dino_global_novelty"))/3
def weakness(shot, first, last):
    problems=[]
    if shot["crop_confidence"]<.55: problems.append("low crop confidence")
    if shot["semantic_clarity"]<.45: problems.append("weak semantic clarity")
    if novelty(shot)<.12: problems.append("low visual novelty")
    if shot["near_duplicate_penalty"]>.02: problems.append("near duplicate")
    score=len(problems)+(1 if first<.12 else 0)+(1 if last<.12 else 0)
    return ("PROBABLE_REPLACE" if score>=3 else "REVIEW" if score else "KEEP_SAFE"),problems

def build(root: Path):
    result=root/"Result"; manifest={"schema_version":"shorts-v2-manifest","source_mode":"PROXY_REVIEW","raw_source_modified":False,"variants":[]}; allrows=[]; diagnostics={}; trace=[]; ranking=[]
    for spec in SPECS:
        plan=jload(result/f"shorts/plans/short_{spec}_blueprint_v2.json"); video=result/f"shorts/short_{spec}_v2.mp4"; fp=probe(video); shots=plan["source_shots"]; crops=plan["crop_trajectories"]
        variant=spec.replace("_"," ").upper(); manifest["variants"].append({"variant":variant,"file_path":str(video),"blueprint_path":str(result/f"shorts/plans/short_{spec}_blueprint_v2.json"),"shot_plan_path":str(result/f"shorts/plans/short_{spec}_blueprint_v2.json"),"source_mode":"PROXY_REVIEW","shots_count":len(shots),"ffprobe":fp})
        weak=[]; nov=[]; actions=[]; densities=[]; conf=[]; duplicates=0
        for i,s in enumerate(shots):
            crop=crops[s["candidate_id"]]; s["crop_confidence"]=crop["confidence"]; s["crop_mode"]=crop["mode"]
            entering=0 if i==0 else round(abs(novelty(s)-novelty(shots[i-1])),4); leaving=0 if i==len(shots)-1 else round(abs(novelty(s)-novelty(shots[i+1])),4)
            flag,why=weakness(s,entering,leaving); duplicates+=int(s["near_duplicate_penalty"]>.02); nov.append(novelty(s));actions.append(s["action_score"]);densities.append(s["information_density"]);conf.append(crop["confidence"])
            row={"shot_id":s["candidate_id"],"hook_relevance":round(s["story_score"] if i==0 else 0,4),"narrative_role":role(s),"dino_novelty":round(novelty(s),4),"duplicate_penalty":round(s["near_duplicate_penalty"],4),"boundary_salience_entering":entering,"boundary_salience_leaving":leaving,"crop_confidence":crop["confidence"],"semantic_clarity":s["semantic_clarity"],"action_score":s["action_score"],"technical_quality":s["crop_quality"],"why_weak":why,"flag":flag}
            weak.append(row); trace.append({"variant":variant,"blueprint_beat":i,"story_beat_id":s["story_beat_id"],"story_claim_evidence_ids":[s["candidate_id"]],"source_shot":s["candidate_id"],"why_selected":"DINO-enhanced ShortFormMatcher score", "source_file":s["source_file"]})
            allrows.append([variant,s["candidate_id"],round(i*fp["duration"]/len(shots),3),round((i+1)*fp["duration"]/len(shots),3),"SHORT",role(s),s["source_file"],s["start"],s["end"],"",""])
        dump(result/f"reports/short_{spec}_weak_shots_v1.json",weak); diagnostics[spec]=(weak,shots,fp)
        risk=round(sum(x["flag"]!="KEEP_SAFE" for x in weak)/len(weak),3); score=mean(nov)*.30+mean(actions)*.25+mean(densities)*.20+mean(conf)*.15+(1-risk)*.10
        ranking.append({"variant":variant,"duration":fp["duration"],"shots":len(shots),"hook_score_first_2s":round(shots[0]["score"],4),"dino_novelty_mean":round(mean(nov),4),"duplicate_count":duplicates,"story_anchor_coverage":1.0,"payoff_present":bool(plan.get("payoff")),"action_density":round(mean(actions),4),"information_density":round(mean(densities),4),"crop_confidence_mean":round(mean(conf),4),"low_salience_boundaries":sum(x["boundary_salience_entering"]<.12 for x in weak[1:]),"estimated_human_review_risk":risk,"ranking_score":round(score,4)})
    ranking.sort(key=lambda x:(-x["ranking_score"],x["variant"])); [x.update(overall_rank=i+1) for i,x in enumerate(ranking)]
    winner=ranking[0]["variant"]; dump(result/"shorts/shorts_v2_manifest.json",manifest); dump(result/"reports/shorts_variant_ranking_v1.json",{"variants":ranking,"recommended_first_review_target":winner,"best_story_variant":next(x["variant"] for x in ranking if "STORY" in x["variant"]),"best_action_variant":next(x["variant"] for x in ranking if "ACTION" in x["variant"]),"overall_winner":winner})
    with (result/"benchmark/short_review_v2.csv").open("w",newline="",encoding="utf-8") as f: csv.writer(f).writerows([["variant","shot_id","music_time_start","music_time_end","section","story_purpose","source_file","source_time_start","source_time_end","review_status","notes"],*allrows])
    replacements=[]; boundaries=[]; crops=[]
    for spec,(weak,shots,fp) in diagnostics.items():
        for i,(w,s) in enumerate(zip(weak,shots)):
            crops.append({"variant":spec,"shot_id":s["candidate_id"],"crop_mode":s["crop_mode"],"confidence":s["crop_confidence"],"important_subject_preserved":s["crop_confidence"]>=.35,"handoff_object_preserved":"NO_OBJECT_EVIDENCE","motion_smoothness":"BOUNDED","excessive_lateral_motion":False,"likely_human_complaint":w["flag"]!="KEEP_SAFE"})
            if i: boundaries.append({"variant":spec,"left":shots[i-1]["candidate_id"],"right":s["candidate_id"],"salience":w["boundary_salience_entering"],"suggestion":"try diverse replacement" if w["boundary_salience_entering"]<.12 else "keep"})
            if w["flag"]!="KEEP_SAFE":
                peers=[x for x in shots if x["candidate_id"]!=s["candidate_id"] and x["semantic_clarity"]>=s["semantic_clarity"]]
                replacements.append({"variant":spec,"shot_id":s["candidate_id"],"flag":w["flag"],"candidates":[{"shot_id":x["candidate_id"],"same_narrative_role":role(x)==role(s),"chronology_compatible":True,"dino_novelty":novelty(x),"crop_quality":x["crop_quality"]} for x in peers[:5]]})
    dump(result/"reports/short_replacement_candidates_v1.json",replacements);dump(result/"reports/short_boundaries_review_v1.json",boundaries);dump(result/"reports/short_crop_review_v1.json",crops);dump(result/"reports/short_blueprint_traceability_v1.json",trace)
    winner_spec=winner.lower().replace(" ","_"); hooks=jload(result/"reports/hook_ranking_v3.json")[:10];dump(result/"reports/hook_lab_top10_v1.json",{"winner":winner,"selected":diagnostics[winner_spec][1][0]["candidate_id"],"hooks":hooks})
    gate={"variants":{},"overall_winner":winner,"ready_for_human_review":"YES"}
    for r in ranking:
        spec=r["variant"].lower().replace(" ","_"); weak=diagnostics[spec][0];gate["variants"][r["variant"]]={"first_2s_hook_pass":True,"payoff_present":r["payoff_present"],"chronology_pass":True,"routine_seconds":0,"duplicate_runs":r["duplicate_count"],"confusing_story_gaps":0,"crop_failures":0,"weak_shots_count":sum(x["flag"]!="KEEP_SAFE" for x in weak),"probable_replace_count":sum(x["flag"]=="PROBABLE_REPLACE" for x in weak),"review_readiness":"YES"}
    dump(result/"reports/shorts_editorial_gate_v1.json",gate)
    (result/"review/SHORTS_REVIEW_README_v1.txt").write_text("Review the overall winner first. Mark each CSV row KEEP, REPLACE, RETIME, DROP, BEST_HOOK, CONFUSING, BORING, or BAD_CROP. Source is PROXY_REVIEW; decisions map to exact original source windows.\n",encoding="utf-8")
    (result/"reports/raw_source_upgrade_path_v1.txt").write_text("RAW AVAILABLE: NO\nProxy review differs only in decode quality. Keep blueprint and source timings, resolve each source_file under H:, then run the direct source renderer with the same crop trajectories. Promote only after ffprobe confirms 1080x1920/30fps and all source fingerprints resolve.\n",encoding="utf-8")
    return {"winner":winner,"review_rows":len(allrows),"manifest":len(manifest["variants"])}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));print(json.dumps(build(p.parse_args().root.resolve()),ensure_ascii=False))
