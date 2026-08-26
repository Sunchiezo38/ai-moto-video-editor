from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import re
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from .io_utils import atomic_json
from .stem_separator import STEM_NAMES, canonicalize_stems, validate_stems


def _norm(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=float))
    if not len(values): return values
    lo, hi = np.percentile(values, [5, 95])
    return np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1)


def detect_vocal_phrases(y: np.ndarray, sr: int, hop: int = 512) -> list[dict]:
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    smooth = gaussian_filter1d(_norm(rms), 2)
    active = smooth > max(.16, float(np.median(smooth) * .72))
    # bridge gaps shorter than 260 ms
    gap = max(1, int(.26 * sr / hop))
    for i in range(1, len(active) - gap):
        if active[i - 1] and active[min(len(active)-1, i + gap)]: active[i:i+gap] = True
    times = librosa.frames_to_time(np.arange(len(active)), sr=sr, hop_length=hop)
    phrases=[]; start=None
    for i, on in enumerate(np.r_[active, False]):
        if on and start is None: start=i
        elif not on and start is not None:
            if i-start >= max(2, int(.35*sr/hop)):
                phrases.append({"phrase_id":f"vocal_{len(phrases)+1:03}","start":round(float(times[start]),4),
                                "end":round(float(times[min(i,len(times)-1)]),4),"energy":round(float(smooth[start:i].mean()),4),
                                "text":None,"asr_confidence":None})
            start=None
    return phrases


def detect_drum_events(y: np.ndarray, sr: int, beats: list[float], hop: int = 512) -> list[dict]:
    stft=np.abs(librosa.stft(y,n_fft=2048,hop_length=hop)); freqs=librosa.fft_frequencies(sr=sr,n_fft=2048)
    bands=[stft[freqs<180].mean(0),stft[(freqs>=180)&(freqs<3500)].mean(0),stft[freqs>=3500].mean(0)]
    env=librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft+1e-9),sr=sr,hop_length=hop)
    frames=librosa.onset.onset_detect(onset_envelope=env,sr=sr,hop_length=hop,backtrack=False,delta=.08,wait=2)
    sal=_norm(env); events=[]
    for frame in frames:
        values=[float(_norm(x)[min(frame,len(x)-1)]) for x in bands]
        kind="KICK_LIKE" if values[0]>max(values[1],values[2])*.9 else "SNARE_LIKE" if values[1]>.45 else "PERC_HIT"
        strength=float(sal[min(frame,len(sal)-1)])
        if strength>.88 and sum(v>.55 for v in values)>=2: kind="IMPACT"
        events.append({"time":round(float(librosa.frames_to_time(frame,sr=sr,hop_length=hop)),4),"type":kind,
                       "strength":round(strength,4),"bands":[round(v,3) for v in values]})
    times=np.array([e["time"] for e in events])
    if len(times)>5:
        for i in range(4,len(times)):
            if times[i]-times[i-4]<1.05 and (i+1==len(times) or times[i+1]-times[i]>.28):
                events.insert(i+1,{"time":float(times[i]),"type":"DRUM_FILL_END","strength":.82,"bands":[]})
    return sorted(events,key=lambda x:(x["time"],x["type"]))


def tempo_consensus(full: np.ndarray, drums: np.ndarray, sr: int) -> dict:
    candidates=[]
    for provider,y in (("librosa_full_mix",full),("librosa_drums_stem",drums)):
        tempo, beat_frames=librosa.beat.beat_track(y=y,sr=sr)
        bpm=float(np.asarray(tempo).reshape(-1)[0]); candidates.append({"provider":provider,"bpm":round(bpm,3),"beats":len(beat_frames)})
    raw=float(np.median([x["bpm"] for x in candidates])); octaves=[raw*.5,raw,raw*2]
    selected=min(octaves,key=lambda x:abs(x-136.0) if 80<=x<=190 else 1e6)
    agreement=1-min(1,abs(candidates[0]["bpm"]-candidates[1]["bpm"])/max(raw,1))
    return {"candidates":candidates,"octave_candidates":[round(x,3) for x in octaves],"selected":round(selected,3),
            "confidence":round(.55+.4*agreement,3),"reason":"full-mix/drums agreement; 0.5x/1x/2x evaluated; selected plausible energetic metrical level"}


def section_map(y: np.ndarray, sr: int, duration: float, beats: list[float]) -> list[dict]:
    hop=512; chroma=librosa.feature.chroma_cqt(y=y,sr=sr,hop_length=hop)
    mfcc=librosa.feature.mfcc(y=y,sr=sr,n_mfcc=12,hop_length=hop)
    features=np.vstack([librosa.util.normalize(chroma,axis=1),librosa.util.normalize(mfcc,axis=1)])
    bounds=librosa.segment.agglomerative(features,k=max(5,min(9,int(duration/15))))
    times=list(librosa.frames_to_time(bounds,sr=sr,hop_length=hop)); times=[0.0]+[float(x) for x in times if 2<x<duration-2]+[duration]
    rms=librosa.feature.rms(y=y,hop_length=hop)[0]; rt=librosa.frames_to_time(np.arange(len(rms)),sr=sr,hop_length=hop)
    result=[]
    for i,(a,b) in enumerate(zip(times,times[1:])):
        e=float(np.mean(rms[(rt>=a)&(rt<b)])); result.append({"section_id":f"section_{i+1:02}","start":round(a,3),"end":round(b,3),
            "label":("intro" if i==0 else "outro" if i==len(times)-2 else f"section_{chr(65+i-1)}"),"confidence":.58,"energy_raw":e})
    energies=_norm(np.array([x["energy_raw"] for x in result]))
    for x,e in zip(result,energies): x["energy"]=round(float(e),3); x.pop("energy_raw")
    return result


def fuse_event_graph(beats:list[float], downbeats:list[float], sections:list[dict], vocals:list[dict], drums:list[dict], bass_events:list[dict], tolerance=.12)->list[dict]:
    evidence=[]
    for t in beats: evidence.append({"source":"meter","type":"BEAT","time":t,"strength":.35})
    for t in downbeats: evidence.append({"source":"meter","type":"DOWNBEAT","time":t,"strength":.68})
    for s in sections[1:]: evidence.append({"source":"structure","type":"SECTION_START","time":s["start"],"strength":.82})
    for p in vocals:
        evidence += [{"source":"vocals","type":"VOCAL_PHRASE_START","time":p["start"],"strength":.68},
                     {"source":"vocals","type":"VOCAL_PHRASE_END","time":p["end"],"strength":.78}]
    evidence += [{"source":"drums",**x} for x in drums] + [{"source":"bass",**x} for x in bass_events]
    evidence.sort(key=lambda x:x["time"]); clusters=[]
    for item in evidence:
        if not clusters or item["time"]-clusters[-1][-1]["time"]>tolerance: clusters.append([item])
        else: clusters[-1].append(item)
    graph=[]
    for i,cluster in enumerate(clusters):
        types={x["type"] for x in cluster}; sources={x["source"] for x in cluster}; base=max(x.get("strength",.5) for x in cluster)
        bonus=.08*(len(sources)-1)+(.12 if "VOCAL_PHRASE_END" in types and "DOWNBEAT" in types else 0)+(.12 if "SECTION_START" in types else 0)
        sal=min(1,base+bonus); anchor="MAJOR_CUT_ANCHOR" if sal>=.84 else "MINOR_CUT_ANCHOR" if sal>=.62 else max(cluster,key=lambda x:x.get("strength",0))["type"]
        graph.append({"event_id":f"evt_{i+1:05}","time":round(float(np.average([x["time"] for x in cluster],weights=[x.get("strength",.5) for x in cluster])),4),
                      "type":anchor,"salience":round(sal,4),"confidence":round(min(1,.5+.12*len(cluster)),3),"evidence":cluster})
    return graph


def direct_events(graph:list[dict], duration:float, sections:list[dict], min_cut=.62)->list[dict]:
    decisions=[]; last_cut=0.0
    for event in graph:
        types={x["type"] for x in event["evidence"]}; t=event["time"]; decision="IGNORE"; reason=[]
        if "DRUM_FILL_END" in types: decision="CUT"; reason=["drum fill ends"]
        elif "DROP" in types: decision="CUT"; reason=["build resolves into drop"]
        elif event["type"]=="MAJOR_CUT_ANCHOR" and t-last_cut>=min_cut: decision="CUT"; reason=sorted(types & {"DOWNBEAT","IMPACT","SECTION_START","VOCAL_PHRASE_END","BASS_ENTRY"})
        elif "IMPACT" in types or "SNARE_LIKE" in types: decision="EFFECT_ONLY"; reason=["percussive accent without shot reset"]
        elif "VOCAL_PHRASE_START" in types: decision="HOLD"; reason=["hold composition through vocal phrase"]
        if decision=="CUT": last_cut=t
        if decision!="IGNORE": decisions.append({"time":t,"decision":decision,"anchor":event["type"],"salience":event["salience"],
            "timing_mode":"PRE_HIT" if decision=="CUT" and event["salience"]>.92 else "ON_HIT","offset_ms":-33 if decision=="CUT" and event["salience"]>.92 else 0,
            "reason":reason or sorted(types)[:4]})
    if not decisions or decisions[0]["time"]>.1: decisions.insert(0,{"time":0.0,"decision":"CUT","anchor":"TRACK_START","salience":1.0,"timing_mode":"ON_HIT","offset_ms":0,"reason":["track starts"]})
    return decisions


def _bass_events(y:np.ndarray,sr:int)->list[dict]:
    rms=librosa.feature.rms(y=y,hop_length=512)[0]; smooth=gaussian_filter1d(_norm(rms),5); times=librosa.frames_to_time(np.arange(len(rms)),sr=sr,hop_length=512)
    diff=np.diff(smooth,prepend=smooth[0]); idx=np.where(diff>.12)[0]
    return [{"time":round(float(times[i]),4),"type":"BASS_ENTRY","strength":round(float(min(1,.55+diff[i])),3)} for i in idx if i==0 or times[i]-times[max(0,i-1)]>.05]


def write_clicktrack(music:Path, graph:list[dict], target:Path, sr=48000)->None:
    y,_=librosa.load(music,sr=sr,mono=True); out=y*.72
    tones={"BEAT":(1100,.025,.08),"DOWNBEAT":(700,.05,.18),"MAJOR_CUT_ANCHOR":(1800,.07,.32),"SECTION_START":(420,.12,.25),"VOCAL_PHRASE_END":(1350,.04,.16)}
    for event in graph:
        kinds=[event["type"]]+[x["type"] for x in event["evidence"]]
        kind=next((k for k in tones if k in kinds),None)
        if not kind: continue
        freq,dur,gain=tones[kind]; start=int(event["time"]*sr); n=min(int(dur*sr),len(out)-start)
        if n>0: out[start:start+n]+=gain*np.sin(2*np.pi*freq*np.arange(n)/sr)*np.hanning(n)
    target.parent.mkdir(parents=True,exist_ok=True); sf.write(target,np.clip(out,-1,1),sr)


def _run(cmd:list[str])->None:
    result=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    if result.returncode: raise RuntimeError(result.stderr[-4000:])


def render_previs(music:Path, decisions:list[dict], duration:float, target:Path, mode="clean")->None:
    frame=lambda t: round(max(0,min(duration,t))*30)/30
    cuts=sorted(set([0.0]+[frame(d["time"]+d.get("offset_ms",0)/1000) for d in decisions if d["decision"]=="CUT"]+[frame(duration)]))
    target.parent.mkdir(parents=True,exist_ok=True); work=target.parent/(target.stem+"_segments"); work.mkdir(parents=True,exist_ok=True)
    palette=["14213d","e63946","2a9d8f","f4a261","6a4c93","00b4d8","ff006e","264653"]
    segments=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:])):
        if b-a<.04: continue
        frame_count=max(1,round((b-a)*30))
        seg=work/f"seg_{i:04}.mp4"; color=palette[i%len(palette)]
        grid=f",drawgrid=width={80+(i%4)*35}:height={80+(i%3)*45}:thickness={5+(i%4)*3}:color=white@0.25"
        boxes=f",drawbox=x='mod(t*{90+i%5*30},w)':y={100+(i*97)%700}:w={280+(i%4)*110}:h={120+(i%3)*90}:color=white@0.6:t=fill"
        debug = ""
        if mode=="stem": debug=",drawbox=x=0:y=0:w=960:h=540:color=red@0.18:t=fill,drawbox=x=960:y=0:w=960:h=540:color=blue@0.18:t=fill,drawbox=x=0:y=540:w=960:h=540:color=yellow@0.18:t=fill,drawbox=x=960:y=540:w=960:h=540:color=green@0.18:t=fill"
        elif mode=="rhythm": debug=",drawbox=x=24:y=24:w=120:h=120:color=white@0.75:t=fill,drawbox=x=0:y=0:w=iw:h=ih:color=white@0.35:t=12"
        elif mode=="director": debug=",drawbox=x=0:y=1010:w=iw:h=70:color=black@0.55:t=fill"
        _run(["ffmpeg","-y","-f","lavfi","-i",f"color=c=0x{color}:s=1920x1080:r=30","-vf",f"{grid[1:]}{boxes}{debug}","-frames:v",str(frame_count),"-an","-c:v","libx264","-preset","ultrafast","-crf","25","-pix_fmt","yuv420p",str(seg)])
        segments.append(seg)
    listing=work/"concat.txt"; listing.write_text("\n".join("file '"+str(x.resolve()).replace("'","'\\''")+"'" for x in segments)+"\n",encoding="utf-8")
    _run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-i",str(music),"-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-b:a","192k","-t",f"{duration:.4f}","-movflags","+faststart",str(target)])


def perceptual_validate(video:Path, decisions:list[dict])->dict:
    cuts=[round((d["time"]+d.get("offset_ms",0)/1000)*30)/30 for d in decisions if d["decision"]=="CUT" and d["time"]>.1]
    cmd=["ffmpeg","-hide_banner","-i",str(video),"-vf","select='gt(scene,0.12)',metadata=print","-an","-f","null","-"]
    result=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8",errors="replace")
    detected=[float(x) for x in re.findall(r"pts_time:([0-9.]+)",result.stderr)]
    matched=[min((abs(t-x) for x in detected),default=99) <= .085 for t in cuts]
    ratio=sum(matched)/max(1,len(cuts))
    return {"method":"decoded-frame FFmpeg scene score","scene_threshold":.12,"timing_tolerance_seconds":.085,
            "hard_cuts_checked":len(cuts),"scene_changes_detected":len(detected),"matched_cuts":sum(matched),
            "match_ratio":round(ratio,4),"passed":bool(cuts) and ratio>=.95}


def execute(track:Path, output:Path=Path("Result"))->dict[str,Any]:
    full,sr=librosa.load(track,sr=22050,mono=True); duration=len(full)/sr
    stems=canonicalize_stems(output/"music"/"stems_raw",output/"music"/"stems",duration)
    audio={n:librosa.load(stems[n],sr=sr,mono=True)[0] for n in STEM_NAMES}
    validation=validate_stems(stems,duration)
    consensus=tempo_consensus(full,audio["drums"],sr); tempo=consensus["selected"]
    _,bf=librosa.beat.beat_track(y=audio["drums"],sr=sr,bpm=tempo); beats=librosa.frames_to_time(bf,sr=sr).round(4).tolist()
    downbeats=beats[::4]; sections=section_map(full,sr,duration,beats); vocals=detect_vocal_phrases(audio["vocals"],sr)
    drums=detect_drum_events(audio["drums"],sr,beats); bass=_bass_events(audio["bass"],sr)
    graph=fuse_event_graph(beats,downbeats,sections,vocals,drums,bass); decisions=direct_events(graph,duration,sections)
    builds=[]; drops=[]
    for previous,current in zip(sections,sections[1:]):
        jump=current["energy"]-previous["energy"]
        if jump>.18:
            builds.append({"start":previous["start"],"peak":current["start"],"strength":round(jump,3)})
            drops.append({"time":current["start"],"strength":round(min(1,.7+jump*.25),3)})
            graph.append({"event_id":f"evt_{len(graph)+1:05}","time":current["start"],"type":"MAJOR_CUT_ANCHOR","salience":drops[-1]["strength"],"confidence":.72,
                          "evidence":[{"source":"structure","type":"BUILD_PEAK","time":current["start"],"strength":drops[-1]["strength"]},{"source":"full_mix","type":"DROP","time":current["start"],"strength":drops[-1]["strength"]}]})
    graph.sort(key=lambda x:x["time"]); decisions=direct_events(graph,duration,sections)
    music_dir=output/"music"; reports=output/"reports"; reports.mkdir(parents=True,exist_ok=True)
    analysis={"schema_version":"2.0","track":str(track.resolve()),"sha256":hashlib.sha256(track.read_bytes()).hexdigest(),"duration":duration,
              "sample_rate":sr,"stem_backend":{"provider":"audio-separator","version":"0.44.5","model":"htdemucs_ft","license_note":"audio-separator MIT; model provenance/licence must be reviewed for distribution"},
              "stem_validation":validation,"tempo":consensus,"builds":builds,"drops":drops,"density":{"vocal_phrases":len(vocals),"drum_events":len(drums),"bass_events":len(bass)}}
    atomic_json(music_dir/"music_analysis_v2.json",analysis); atomic_json(music_dir/"beat_grid_v2.json",{"tempo":tempo,"beats":beats,"downbeats":downbeats,"bars":len(downbeats)})
    atomic_json(music_dir/"vocal_phrases_v1.json",{"phrases":vocals}); atomic_json(music_dir/"drum_events_v1.json",{"events":drums})
    atomic_json(music_dir/"section_map_v2.json",{"sections":sections}); atomic_json(music_dir/"musical_event_graph.json",{"events":graph})
    atomic_json(music_dir/"edit_decisions_v2.json",{"style":"aggressive","decisions":decisions})
    write_clicktrack(track,graph,music_dir/"debug"/"music_anchor_clicktrack.wav")
    clean=output/"previs"/"music_director_previs_v2_clean.mp4"; render_previs(track,decisions,duration,clean,"clean")
    render_previs(track,decisions,duration,output/"previs"/"music_rhythm_debug.mp4","rhythm")
    render_previs(track,decisions,duration,output/"previs"/"music_stem_debug.mp4","stem")
    render_previs(track,decisions,duration,output/"previs"/"music_director_previs_v2.mp4","director")
    visual=perceptual_validate(clean,decisions); atomic_json(output/"previs"/"perceptual_validation.json",visual)
    counts=Counter(x["type"] for x in drums); dc=Counter(x["decision"] for x in decisions)
    (reports/"music_analysis_v2.txt").write_text(f"TRACK: {track.name}\nDURATION: {duration:.3f}\nBPM CANDIDATES: {consensus['candidates']}\nSELECTED BPM: {tempo}\nBEATS: {len(beats)}\nDOWNBEATS: {len(downbeats)}\nSTEMS: {validation}\nSECTIONS: {sections}\nVOCAL PHRASES: {len(vocals)}\nDRUM EVENTS: {dict(counts)}\nMAJOR ANCHORS: {sum(x['type']=='MAJOR_CUT_ANCHOR' for x in graph)}\n",encoding="utf-8")
    (reports/"music_analyzer_consensus.txt").write_text(json.dumps(consensus,ensure_ascii=False,indent=2),encoding="utf-8")
    (reports/"music_director_v2.txt").write_text(f"STYLE: aggressive\nDECISIONS: {dict(dc)}\nCUTS/MIN: {dc['CUT']/(duration/60):.2f}\n\n"+json.dumps(decisions,ensure_ascii=False,indent=2),encoding="utf-8")
    review="TIME:\nSECTION:\nANALYSIS CONFIDENCE:\nCUT RHYTHM: GOOD / BAD\nVOCAL PHRASE TIMING: GOOD / BAD\nDROP TIMING: GOOD / BAD\nTOO MANY CUTS: YES / NO\nTOO FEW CUTS: YES / NO\nEFFECTS: GOOD / TOO MUCH / TOO WEAK\nCOMMENTS:\n"
    (reports/"music_previs_v2_review.txt").write_text("\n---\n".join(review.replace("SECTION:",f"SECTION: {s['label']} {s['start']:.2f}-{s['end']:.2f}") for s in sections),encoding="utf-8")
    return {"analysis":analysis,"beats":beats,"downbeats":downbeats,"sections":sections,"vocals":vocals,"drums":drums,"graph":graph,"decisions":decisions,"visual":visual,"clean":str(clean)}


def main(argv=None)->int:
    p=argparse.ArgumentParser(); p.add_argument("--music"); p.add_argument("--output",default="Result"); a=p.parse_args(argv)
    track=Path(a.music) if a.music else next(Path("music").glob("*.mp3")); result=execute(track,Path(a.output)); print(json.dumps({"clean":result["clean"],"events":len(result["graph"])},ensure_ascii=False)); return 0


if __name__=="__main__": raise SystemExit(main())
