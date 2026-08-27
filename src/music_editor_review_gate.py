from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .io_utils import atomic_json


CUT_COLUMNS = ["cut_index","time","phrase_id","motif","primary_reason","secondary_reasons",
               "support_family_count","support_families","nearest_vocal_end_ms","nearest_fill_end_ms",
               "nearest_downbeat_ms","nearest_section_boundary_ms","transition_type","timing_mode","confidence","qa_flag"]
TRANSITION_COLUMNS = ["time","type","from_phrase","to_phrase","from_role","to_role","anchor_reason",
                      "support_families","planned_peak","rendered_peak","frame_error","energy_delta","qa_flag"]


def _nearest_ms(time: float, points: list[float]) -> int | None:
    return round(min((abs(time-x) for x in points), default=math.inf)*1000) if points else None


def _phrase_at(phrases: list[dict], time: float) -> dict:
    return next((p for p in phrases if p["start"] <= time < p["end"]), phrases[-1])


def _inside_vocal(time: float, vocals: list[dict]) -> bool:
    return any(v["start"]+.25 < time < v["end"]-.35 for v in vocals)


def cut_qa(cuts: list[dict], phrases: list[dict], vocals: list[dict], fill_ends: list[float],
           downbeats: list[float], section_bounds: list[float]) -> list[dict]:
    rows=[]
    for i,cut in enumerate(cuts):
        prev=cuts[i-1]["time"] if i else 0; nxt=cuts[i+1]["time"] if i+1<len(cuts) else phrases[-1]["end"]
        flags=[]; support=len(cut.get("support_families",[])); reason=cut["primary_reason"]
        if support < 2 and cut.get("music_anchored"): flags.append("WEAK_SUPPORT")
        if _inside_vocal(cut["time"],vocals) and reason!="VOCAL_PHRASE_END": flags.append("MID_VOCAL")
        if cut["time"]-prev < .9: flags.append("TOO_CLOSE_PREVIOUS")
        if nxt-cut["time"] < .9: flags.append("TOO_CLOSE_NEXT")
        if reason not in {"DROP_SECTION_RESET","VOCAL_PHRASE_END","DRUM_FILL_END","MULTISTEM_DOWNBEAT_CONVERGENCE","STRONG_LOCAL_NOVELTY"} and cut.get("music_anchored"):
            flags.append("NO_STRONG_MUSICAL_REASON")
        row={"cut_index":i+1,"time":round(cut["time"],4),"phrase_id":cut["phrase_id"],"motif":cut["motif"],
             "primary_reason":reason,"secondary_reasons":"","support_family_count":support,
             "support_families":"|".join(cut.get("support_families",[])),"nearest_vocal_end_ms":_nearest_ms(cut["time"],[v["end"] for v in vocals]),
             "nearest_fill_end_ms":_nearest_ms(cut["time"],fill_ends),"nearest_downbeat_ms":_nearest_ms(cut["time"],downbeats),
             "nearest_section_boundary_ms":_nearest_ms(cut["time"],section_bounds),"transition_type":cut.get("transition","HARD_CUT"),
             "timing_mode":"MUSIC_ANCHORED" if cut.get("music_anchored") else "PACING_PLANNED",
             "confidence":round(min(1.0,max(0.0,float(cut.get("score",0)))),4),"qa_flag":"|".join(flags) if flags else "OK"}
        rows.append(row)
    return rows


def transition_qa(transitions: list[dict], phrases: list[dict]) -> list[dict]:
    rows=[]
    for tr in transitions:
        if tr["transition_type"]=="HARD_CUT": continue
        before=max((p for p in phrases if p["end"]<=tr["cut_time"]+.001),key=lambda p:p["end"],default=phrases[0])
        after=_phrase_at(phrases,tr["cut_time"]+.001); rendered=tr["peak_time"]
        frame_error=round((rendered-tr["peak_time"])*30)
        mismatch=(tr["transition_type"] in {"WHITE_FLASH","ZOOM_THROUGH"} and after["edit_role"]!="DROP_RESET")
        rows.append({"time":tr["cut_time"],"type":tr["transition_type"],"from_phrase":before["phrase_id"],"to_phrase":after["phrase_id"],
                     "from_role":tr["from_role"],"to_role":tr["to_role"],"anchor_reason":tr["reason"],
                     "support_families":"|".join(tr["support_families"]),"planned_peak":tr["peak_time"],"rendered_peak":rendered,
                     "frame_error":frame_error,"energy_delta":tr["energy_delta"],"qa_flag":"TRANSITION_MISMATCH" if mismatch or abs(frame_error)>1 else "OK"})
    return rows


def shot_manifest(cuts: list[dict], timeline: list[dict], phrases: list[dict], vocals: list[dict], duration: float) -> list[dict]:
    boundaries=[0.0]+[x["time"] for x in cuts]+[duration]; shots=[]
    for i,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
        p=_phrase_at(phrases,(a+b)/2); cut_in=cuts[i-1] if i else None; cut_out=cuts[i] if i<len(cuts) else None
        effects=[x for x in timeline if x["action"]=="VISIBLE_EFFECT" and a<=x["time"]<b]
        active=sum(max(0,min(b,v["end"])-max(a,v["start"])) for v in vocals)/(b-a)
        support=(cut_in or {}).get("support_families",[])
        confidence=min(1.0,max(0.0,float((cut_in or {}).get("score",1 if i==0 else 0))))
        shots.append({"shot_id":f"shot_{i+1:03}","start":round(a,4),"end":round(b,4),"duration":round(b-a,4),
                      "phrase_id":p["phrase_id"],"phrase_role":p["edit_role"],"motif":p["motif"],
                      "cut_in_reason":(cut_in or {}).get("primary_reason","TRACK_START"),"cut_out_reason":(cut_out or {}).get("primary_reason","TRACK_END"),
                      "support_families":support,"transition_in":(cut_in or {}).get("transition","NONE"),
                      "transition_out":(cut_out or {}).get("transition","NONE"),"effect_count":len(effects),
                      "vocal_active_fraction":round(active,4),"drum_density":p["drum_density"],"energy":p["energy"],
                      "confidence":round(confidence,4)})
    return shots


def shot_duration_qa(shots: list[dict]) -> dict:
    values=np.array([x["duration"] for x in shots]); by_role=defaultdict(list)
    for x in shots: by_role[x["phrase_role"]].append(x["duration"])
    long=[]
    for x in shots:
        justified=x["phrase_role"] in {"VOCAL_HOLD","VOCAL_HOLD_RELEASE","BREAK_BREATHE","OUTRO_RELEASE"} or x["cut_out_reason"] in {"PACING_PLANNED","TRACK_END"}
        if x["duration"]>4 and not justified: long.append({**x,"qa_flag":"LONG_UNJUSTIFIED"})
    return {"count":len(shots),"min":round(float(values.min()),3),"p05":round(float(np.percentile(values,5)),3),
            "p25":round(float(np.percentile(values,25)),3),"median":round(float(np.median(values)),3),"p75":round(float(np.percentile(values,75)),3),
            "p95":round(float(np.percentile(values,95)),3),"max":round(float(values.max()),3),"shots_over_3s":int(sum(values>3)),
            "shots_over_4s":int(sum(values>4)),"shots_over_5s":int(sum(values>5)),"shots_under_1s":int(sum(values<1)),"shots_under_075s":int(sum(values<.75)),
            "flagged_over_4s":long,"by_phrase_role":{k:{"count":len(v),"median":round(float(np.median(v)),3),"max":round(max(v),3)} for k,v in by_role.items()}}


def motif_qa(phrases: list[dict]) -> dict:
    repeated=[]; i=0
    while i<len(phrases):
        j=i+1
        while j<len(phrases) and phrases[j]["motif"]==phrases[i]["motif"]: j+=1
        if j-i>=3: repeated.append({"motif":phrases[i]["motif"],"start_phrase":phrases[i]["phrase_id"],"count":j-i,"qa_flag":"REPEAT_3PLUS"})
        i=j
    rate=sum(a["motif"]==b["motif"] for a,b in zip(phrases,phrases[1:]))/max(1,len(phrases)-1)
    mapping=defaultdict(Counter)
    for p in phrases: mapping[p["edit_role"]][p["motif"]]+=1
    return {"usage":dict(Counter(p["motif"] for p in phrases)),"consecutive_repeats":repeated,"repetition_rate":round(rate,3),
            "role_to_motif":{k:dict(v) for k,v in mapping.items()},"flagged":len(repeated)}


def suspicious_ranking(cut_rows: list[dict], shots: list[dict], motif_report: dict) -> list[dict]:
    shot_by_end={round(x["end"],3):x for x in shots}; output=[]
    for row in cut_rows:
        reasons=[]; score=0
        flags=row["qa_flag"].split("|")
        weights={"WEAK_SUPPORT":3,"MID_VOCAL":4,"TOO_CLOSE_PREVIOUS":3,"TOO_CLOSE_NEXT":3,"TRANSITION_MISMATCH":4,"NO_STRONG_MUSICAL_REASON":2}
        for f in flags:
            if f in weights: reasons.append(f); score+=weights[f]
        shot=shot_by_end.get(round(row["time"],3)); duration=shot["duration"] if shot else 0
        if duration>4: reasons.append("LONG_SHOT"); score+=2
        if duration<1: reasons.append("SHORT_SHOT"); score+=3
        score += max(0,1-float(row["confidence"]))
        output.append({"time":row["time"],"reason":"|".join(reasons) if reasons else "LOWEST_RELATIVE_CONFIDENCE",
                       "phrase":row["phrase_id"],"shot_duration":duration,"support":row["support_families"],"score":round(score,4),
                       "recommended_human_question":"Does this boundary feel earned by the audible phrase, fill, or structural change?"})
    return sorted(output,key=lambda x:(-x["score"],x["time"]))[:20]


def chunk_ranges(duration: float, length=15.0, overlap=2.0) -> list[tuple[float,float]]:
    ranges=[]; start=0.0
    while start<duration-.01:
        end=min(duration,start+length); ranges.append((round(start,3),round(end,3)))
        if end>=duration: break
        start=end-overlap
    return ranges


def _run(cmd:list[str])->None:
    r=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode: raise RuntimeError(r.stderr[-5000:])


def probe_media(path: Path) -> dict:
    r=subprocess.run(["ffprobe","-v","error","-show_entries","stream=codec_type,width,height,r_frame_rate","-show_entries","format=duration","-of","json",str(path)],capture_output=True,text=True,encoding="utf-8",errors="replace")
    if r.returncode: raise RuntimeError(r.stderr)
    data=json.loads(r.stdout); video=next((x for x in data["streams"] if x["codec_type"]=="video"),{})
    return {"duration":float(data["format"]["duration"]),"width":video.get("width"),"height":video.get("height"),
            "fps":video.get("r_frame_rate"),"audio_present":any(x["codec_type"]=="audio" for x in data["streams"])}


def _safe(text:str)->str: return text.replace("\\","/").replace("'","\\'").replace(":","\\:").replace(",","\\,")


def render_full(source:Path,target:Path,shots:list[dict],cuts:list[dict],transitions:list[dict],vocals:list[dict],fill_ends:list[float],duration:float)->None:
    filters=["drawbox=x=0:y=0:w=iw:h=170:color=black@0.68:t=fill"]
    for s in shots:
        text=f"{s['phrase_id']} | {s['phrase_role']} | {s['motif']} | SHOT {s['duration']:.2f}s | IN {s['cut_in_reason']} | {','.join(s['support_families']) or '-'} | {s['transition_in']}"
        filters.append(f"drawtext=text='{_safe(text)}':x=28:y=28:fontsize=27:fontcolor=white:enable='between(t,{s['start']},{s['end']})'")
    for c in cuts: filters.append(f"drawtext=text='CUT':x=(w-text_w)/2:y=(h-text_h)/2:fontsize=100:fontcolor=white:borderw=5:bordercolor=black:enable='between(t,{c['time']},{c['time']+.16})'")
    for tr in transitions:
        if tr["transition_type"]!="HARD_CUT": filters.append(f"drawtext=text='TRANSITION\\: {tr['transition_type']}':x=(w-text_w)/2:y=780:fontsize=50:fontcolor=yellow:borderw=3:bordercolor=black:enable='between(t,{tr['start_time']},{tr['end_time']})'")
    for t,label in [(v["end"],"VOCAL END") for v in vocals]+[(x,"FILL END") for x in fill_ends]:
        filters.append(f"drawtext=text='{label}':x=40:y=950:fontsize=30:fontcolor=cyan:enable='between(t,{t},{t+.18})'")
    target.parent.mkdir(parents=True,exist_ok=True)
    _run(["ffmpeg","-y","-i",str(source),"-vf",",".join(filters),"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","copy","-t",str(duration),"-movflags","+faststart",str(target)])


def render_clean_timeline(clean:Path,click:Path,target:Path,phrases:list[dict],cuts:list[dict],vocals:list[dict],fill_ends:list[float],drops:list[float],sections:list[dict],duration:float)->None:
    right=["drawbox=x=35:y=100:w=890:h=12:color=gray:t=fill",f"drawbox=x='35+890*t/{duration}':y=70:w=5:h=850:color=white:t=fill"]
    lanes=[([c["time"] for c in cuts],220,"red"),([v["end"] for v in vocals],350,"cyan"),(fill_ends,480,"yellow"),(drops,610,"magenta"),([s["start"] for s in sections],740,"green")]
    for points,y,color in lanes:
        for t in points: right.append(f"drawbox=x={35+890*t/duration:.2f}:y={y}:w=6:h=55:color={color}:t=fill")
    right += ["drawtext=text='CUTS':x=35:y=180:fontsize=25:fontcolor=red","drawtext=text='VOCAL ENDS':x=35:y=310:fontsize=25:fontcolor=cyan","drawtext=text='FILL ENDS':x=35:y=440:fontsize=25:fontcolor=yellow","drawtext=text='DROPS':x=35:y=570:fontsize=25:fontcolor=magenta","drawtext=text='SECTIONS':x=35:y=700:fontsize=25:fontcolor=green"]
    graph="[0:v]scale=960:1080[l];[1:v]"+",".join(right)+"[r];[l][r]hstack=inputs=2[v]"
    _run(["ffmpeg","-y","-i",str(clean),"-f","lavfi","-i",f"color=black:s=960x1080:r=30:d={duration}","-i",str(click),"-filter_complex",graph,"-map","[v]","-map","2:a:0","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","192k","-t",str(duration),"-movflags","+faststart",str(target)])


def execute(output=Path("Result"),render=True)->dict[str,Any]:
    music=output/"music"; reports=output/"reports"; review=output/"review"; reports.mkdir(parents=True,exist_ok=True); review.mkdir(parents=True,exist_ok=True)
    analysis=json.loads((music/"music_analysis_v2.json").read_text(encoding="utf-8")); duration=analysis["duration"]
    phrases=json.loads((music/"phrase_edit_plan_v1.json").read_text(encoding="utf-8"))["phrases"]
    timeline=json.loads((music/"editorial_action_timeline_v3_phrase_balanced.json").read_text(encoding="utf-8")); cuts=[x for x in timeline if x["action"]=="CUT"]
    transitions=json.loads((music/"transition_plan_v3.json").read_text(encoding="utf-8"))["transitions"]
    vocals=json.loads((music/"vocal_phrases_v1.json").read_text(encoding="utf-8"))["phrases"]
    candidates=json.loads((music/"edit_candidates_v1.json").read_text(encoding="utf-8"))["candidates"]
    sections=json.loads((music/"section_pacing_plan_v3.json").read_text(encoding="utf-8"))["sections"]
    grid=json.loads((music/"metrical_grid_v3.json").read_text(encoding="utf-8"))["beats"]
    fill_ends=sorted({e["time"] for c in candidates for e in c.get("raw_evidence",[]) if e.get("type")=="DRUM_FILL_END"})
    downbeats=[b["timestamp"] for b in grid if b.get("beat_in_bar")==1]; section_bounds=sorted({s["start"] for s in sections}|{s["end"] for s in sections})
    rows=cut_qa(cuts,phrases,vocals,fill_ends,downbeats,section_bounds); trans_rows=transition_qa(transitions,phrases)
    shots=shot_manifest(cuts,timeline,phrases,vocals,duration); shot_report=shot_duration_qa(shots); motif_report=motif_qa(phrases)
    suspicious=suspicious_ranking(rows,shots,motif_report)
    atomic_json(review/"music_editor_review_manifest_v1.json",{"schema_version":"1.0","timeline_source":"editorial_action_timeline_v3_phrase_balanced.json","shots":shots})
    for path,fields,data in [(reports/"cut_timing_qa_v1.csv",CUT_COLUMNS,rows),(reports/"transition_qa_v1.csv",TRANSITION_COLUMNS,trans_rows)]:
        with path.open("w",newline="",encoding="utf-8-sig") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(data)
    mid=[c for c in cuts if _inside_vocal(c["time"],vocals)]; near=[c for c in cuts if _nearest_ms(c["time"],[v["end"] for v in vocals])<=400]
    vocal_report={"vocal_phrase_count":len(vocals),"cuts_inside_vocal_phrases":len(mid),"cuts_near_vocal_phrase_ends":len(near),"midphrase_cut_rate":round(len(mid)/len(cuts),3),"phrase_end_cut_rate":round(len(near)/len(vocals),3),"average_distance_cut_to_vocal_end_ms":round(mean(_nearest_ms(c["time"],[v["end"] for v in vocals]) for c in cuts)),"worst_10_suspicious_midphrase_cuts":[c["time"] for c in mid[:10]]}
    (reports/"vocal_continuity_qa_v1.txt").write_text(json.dumps(vocal_report,indent=2),encoding="utf-8")
    fills=[]
    for end in fill_ends:
        start=max(0,end-.8); inside=[c["time"] for c in cuts if start<c["time"]<end-.15]; fx=[x["time"] for x in timeline if x["action"]=="VISIBLE_EFFECT" and start<=x["time"]<=end]; near_cut=any(abs(c["time"]-end)<=.35 for c in cuts); p=_phrase_at(phrases,end)
        fills.append({"fill_start":round(start,3),"fill_end":round(end,3),"cuts_inside_fill":inside,"effects_inside_fill":fx,"cut_near_fill_end":near_cut,"phrase_role":p["edit_role"],"qa":"OK" if not inside and (near_cut or p["motif"]!="FILL_RELEASE") else "FLAGGED"})
    (reports/"fill_qa_v1.txt").write_text(json.dumps({"fills":fills},indent=2),encoding="utf-8")
    builds=[]
    for build,drop in zip(analysis.get("builds",[]),analysis.get("drops",[])):
        local=[0 if build["start"]==0 else build["start"]]+[c["time"] for c in cuts if build["start"]<c["time"]<drop["time"]]+[drop["time"]]
        post=next((c["time"]-drop["time"] for c in cuts if c["time"]>drop["time"]+.25),duration-drop["time"])
        tr=next((x["transition_type"] for x in transitions if abs(x["cut_time"]-drop["time"])<.25),"HARD_CUT")
        builds.append({"build_start":build["start"],"build_end":build["peak"],"predrop_interval":[max(build["start"],drop["time"]-2),drop["time"]],"drop_time":drop["time"],"shot_durations":[round(b-a,3) for a,b in zip(local,local[1:])],"effect_density":sum(build["start"]<=x["time"]<drop["time"] for x in timeline if x["action"]=="VISIBLE_EFFECT")/max((drop["time"]-build["start"])/60,.01),"transition_at_drop":tr,"postdrop_first_shot_duration":round(post,3),"qa":"OK" if tr!="HARD_CUT" and post>=.9 else "FLAGGED"})
    (reports/"build_drop_qa_v1.txt").write_text(json.dumps({"sequences":builds},indent=2),encoding="utf-8")
    atomic_json(reports/"shot_duration_qa_v1.json",shot_report)
    (reports/"motif_qa_v1.txt").write_text(json.dumps(motif_report,indent=2),encoding="utf-8")
    effects=[x for x in timeline if x["action"]=="VISIBLE_EFFECT"]; repetitions=sum(a["effect"]==b["effect"] for a,b in zip(effects,effects[1:]))/max(1,len(effects)-1); by_role=defaultdict(int)
    for x in effects: by_role[_phrase_at(phrases,x["time"])["edit_role"]]+=1
    effect_report={"visible_effects_per_minute":round(len(effects)/(duration/60),3),"same_effect_repetition_rate":round(repetitions,3),"effect_family_distribution":dict(Counter(x["effect"] for x in effects)),"effect_density_by_phrase_role":dict(by_role),"special_effects_count":len([x for x in transitions if x["transition_type"]!="HARD_CUT"]),"passed":repetitions<=.25}
    atomic_json(reports/"effect_qa_v1.json",effect_report)
    (reports/"suspicious_edit_moments_v1.txt").write_text("\n\n".join(f"RANK {i}\nTIME {x['time']:.3f}\nREASON {x['reason']}\nPHRASE {x['phrase']}\nSHOT {x['shot_duration']:.3f}\nSUPPORT {x['support'] or '-'}\nQUESTION {x['recommended_human_question']}" for i,x in enumerate(suspicious,1)),encoding="utf-8")
    checklist="""[ ] Intro feels active enough\n[ ] No dead >3s intro shot\n[ ] Vocal lines generally hold\n[ ] Vocal endings feel natural for cuts\n[ ] Fills build and release\n[ ] Drops feel like structural resets\n[ ] Transitions are not random\n[ ] Special transitions land correctly\n[ ] Effects are not repetitive\n[ ] No machine-gun region\n[ ] No dead visual plateau\n[ ] v7 feels better than v6\n[ ] Ready for real footage\n\nAPPROVED_FOR_FOOTAGE = YES / NO\n"""
    (review/"HUMAN_REVIEW_CHECKLIST.txt").write_text(checklist,encoding="utf-8")
    full=review/"music_editor_review_v1.mp4"; clean_review=review/"music_editor_clean_click_review_v1.mp4"; ranges=chunk_ranges(duration); chunk_dir=review/"chunks"; chunk_dir.mkdir(parents=True,exist_ok=True)
    if render:
        render_full(output/"previs"/"music_phrase_planner_v7_balanced_clean.mp4",full,shots,cuts,transitions,vocals,fill_ends,duration)
        render_clean_timeline(output/"previs"/"music_phrase_planner_v7_balanced_clean.mp4",music/"debug"/"phrase_planner_clicktrack_v1.wav",clean_review,phrases,cuts,vocals,fill_ends,[x["time"] for x in analysis.get("drops",[])],sections,duration)
        for i,(a,b) in enumerate(ranges,1): _run(["ffmpeg","-y","-ss",str(a),"-i",str(full),"-t",str(b-a),"-c:v","libx264","-preset","veryfast","-crf","24","-c:a","aac","-b:a","160k",str(chunk_dir/f"review_chunk_{i:02}_{a:06.2f}-{b:06.2f}.mp4")])
    atomic_json(chunk_dir/"chunk_manifest.json",{"duration":duration,"overlap_seconds":2.0,"chunks":[{"index":i,"start":a,"end":b,"duration":round(b-a,3)} for i,(a,b) in enumerate(ranges,1)]})
    return {"cuts":rows,"transitions":trans_rows,"vocal":vocal_report,"fills":fills,"builds":builds,"shots":shot_report,"motifs":motif_report,"effects":effect_report,"suspicious":suspicious,"chunks":ranges,"paths":{"full":full,"clean":clean_review}}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--output",default="Result"); p.add_argument("--no-render",action="store_true"); a=p.parse_args(argv)
    result=execute(Path(a.output),not a.no_render); print(json.dumps({"cuts":len(result["cuts"]),"transitions":len(result["transitions"]),"chunks":len(result["chunks"])},ensure_ascii=False)); return 0


if __name__=="__main__": raise SystemExit(main())
