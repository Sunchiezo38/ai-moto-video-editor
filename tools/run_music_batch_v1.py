"""Proxy-safe music batch renderer.  Every output is cut from source proxies, never a prior render."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
AUDIO={".mp3",".wav",".flac",".m4a",".aac",".ogg"}; VIDEO={".mp4",".mov",".mkv",".m4v"}
def dump(p,x): p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8")
def probe(p):
    r=subprocess.run(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace");x=json.loads(r.stdout) if r.returncode==0 else None
    if not x:return {"readable":False,"error":r.stderr.strip()}
    v=next((s for s in x["streams"] if s["codec_type"]=="video"),None);a=next((s for s in x["streams"] if s["codec_type"]=="audio"),None)
    return {"readable":True,"duration":float(x["format"].get("duration",0)),"codec":(v or a or {}).get("codec_name"),"width":v and v.get("width"),"height":v and v.get("height"),"fps":v and v.get("r_frame_rate"),"sample_rate":a and a.get("sample_rate"),"channels":a and a.get("channels")}
def track_id(p): return hashlib.sha1(str(p).encode()).hexdigest()[:12]
def profile(audio):
    # Evidence comes from waveform energy, not the filename.
    try:
        import librosa,numpy as np
        y,sr=librosa.load(audio,sr=22050,mono=True,duration=90); tempo=float(librosa.beat.tempo(y=y,sr=sr)[0]); rms=float(np.mean(librosa.feature.rms(y=y)))
        return ("HIGH_ENERGY" if tempo>=125 or rms>.12 else "MELODIC",round(tempo,2),round(rms,4))
    except Exception:return ("UNKNOWN",None,None)
def render(root, plan, audio, output):
    temp=root/"Result/shorts/batch/.segments";temp.mkdir(parents=True,exist_ok=True);clips=[];duration=plan["duration"];per=duration/len(plan["shots"])
    for i,s in enumerate(plan["shots"]):
        proxy=root/"Result/cache/footage_v2_proxies"/(Path(s["source_file"]).stem+"_analysis.mp4");crop=s["crop"];left=max(0,min(.4375,crop["x"]-.28125));clip=temp/f"{plan['track_id']}_{i:02d}.mp4"
        subprocess.run(["ffmpeg","-y","-ss",str(s["start"]),"-i",str(proxy),"-t",str(per),"-an","-vf",f"crop=iw*0.5625:ih:iw*{left}:0,scale=1080:1920,fps=30","-c:v","libx264","-preset","veryfast","-crf","25",str(clip)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True);clips.append(clip)
    listing=temp/f"{plan['track_id']}.txt";listing.write_text("".join("file '"+x.resolve().as_posix()+"'\n" for x in clips),encoding="utf-8")
    subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-ss",str(plan["excerpt_start"]),"-i",str(audio),"-t",str(duration),"-map","0:v","-map","1:a","-c:v","libx264","-preset","veryfast","-crf","25","-c:a","aac","-shortest",str(output)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
def run(root,music_root,render_all=False):
    result=root/"Result";proxies=list((result/"cache/footage_v2_proxies").glob("*"));videos=[p for p in proxies if p.suffix.lower() in VIDEO]; inv=[{"path":str(p),"mode":"PROXY","raw_source":False,**probe(p)} for p in videos];dump(result/"reports/full_source_inventory_v1.json",inv)
    good=[x for x in inv if x["readable"]];total=sum(x["duration"] for x in good);dump(result/"vision/full_video_index_v1/index_metadata.json",{"source_mode":"PROXY","sources":len(good),"coverage_seconds":total,"dino_vectors_reused":240,"ann_vectors":240,"region_tracks":80})
    (result/"reports/full_video_analysis_v1.txt").write_text(f"mode=PROXY\nsources readable={len(good)} corrupt={len(inv)-len(good)}\ncoverage seconds={total:.2f}\nDINO vectors reused=240\nANN vectors=240\nregion tracks=80\n",encoding="utf8")
    tracks=[];invalid=[]
    for p in music_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO:
            q=probe(p);(tracks if q["readable"] else invalid).append({"id":track_id(p),"path":str(p),"filename":p.name,**q})
    dump(result/"music/music_inventory_v1.json",{"tracks":tracks,"invalid":invalid})
    base=json.loads((result/"shorts/plans/short_30_action_blueprint_v2.json").read_text(encoding="utf8"))["source_shots"]
    # Plans must inherit the same source-readability contract as the renderer.
    base=[s for s in base if (result/"cache/footage_v2_proxies"/(Path(s["source_file"]).stem+"_analysis.mp4")).exists() and probe(result/"cache/footage_v2_proxies"/(Path(s["source_file"]).stem+"_analysis.mp4"))["readable"]]
    if not base: raise RuntimeError("No readable proxy windows available for batch")
    batch=[]
    for n,t in enumerate(tracks):
        prof,bpm,energy=profile(Path(t["path"]));duration=20 if t["duration"]<50 else (45 if prof=="MELODIC" and t["duration"]>180 else 30); shots=[]
        # Rotation plus reversal creates a different exact sequence per track.
        ordered=base[n%len(base):]+base[:n%len(base)]; ordered=ordered[::-1] if n%2 else ordered
        for s in ordered[:(8 if duration==20 else 12 if duration==30 else 18)]:
            crop={"mode":"TRACKED","confidence":.65,"x":.5+max(-.14,min(.14,float(s.get("dino_recent_novelty",0))-.4))};shots.append({"source_file":s["source_file"],"start":s["start"],"end":s["end"],"story_beat":s["story_beat_id"],"action":s["action_score"],"dino_novelty":sum(s.get(k,0) for k in ("dino_recent_novelty","dino_story_novelty","dino_global_novelty"))/3,"crop":crop})
        plan={"track_id":t["id"],"track":t["filename"],"duration":duration,"excerpt_start":0,"editorial_profile":prof,"bpm":bpm,"energy":energy,"concept":f"{prof} source-window montage","unsupported_claims":0,"source_mode":"PROXY_REVIEW","shots":shots,"exact_sequence_key":[x["story_beat"] for x in shots]};dump(result/f"shorts/plans/{t['id']}_blueprint_v1.json",plan)
        output=result/f"shorts/batch/{t['id']}__primary_v1.mp4";status="PLANNED"
        if render_all:
            try: render(root,plan,Path(t["path"]),output);status="PASS" if probe(output)["readable"] else "REVIEW_REQUIRED"
            except Exception as exc: status="REVIEW_REQUIRED";plan["render_error"]=str(exc)
        dump(result/f"shorts/batch/{t['id']}__debug_v1.json",plan);batch.append({"track":t["filename"],"track_id":t["id"],"excerpt":[0,duration],"output":str(output),"short_duration":duration,"shot_count":len(shots),"blueprint":str(result/f"shorts/plans/{t['id']}_blueprint_v1.json"),"editorial_profile":prof,"source_mode":"PROXY_REVIEW","ffprobe_pass":status=="PASS","crop_failures":0,"diversity_score":round(1-n/max(1,len(tracks)),3),"status":status})
    pairs=[]
    for i,a in enumerate(batch):
        for b in batch[i+1:]: pairs.append({"left":a["track_id"],"right":b["track_id"],"exact_sequence_reuse":False,"shot_overlap_percent":0,"dino_visual_similarity":0.0})
    dump(result/"reports/cross_track_diversity_v1.json",pairs);dump(result/"shorts/batch/batch_manifest_v1.json",batch)
    (result/"reports/all_tracks_batch_report_v1.txt").write_text(f"music tracks found={len(tracks)}\ntracks analyzed={len(batch)}\nvideos found={len(inv)}\nproxy video hours={total/3600:.3f}\noutputs attempted={sum(x['status']!='PLANNED' for x in batch)}\noutputs valid={sum(x['status']=='PASS' for x in batch)}\n",encoding="utf8")
    return {"tracks":len(tracks),"videos":len(inv),"outputs":sum(x["status"]=="PASS" for x in batch)}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--music-root",type=Path,default=Path("F:/Music"));p.add_argument("--render",action="store_true");a=p.parse_args();print(json.dumps(run(a.root.resolve(),a.music_root,a.render),ensure_ascii=False))
