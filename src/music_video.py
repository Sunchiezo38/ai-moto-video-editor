from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

from .dataset_engine import build_dataset
from .effects import REGISTRY, plan_effects
from .io_utils import atomic_json
from .music_engine import build_music_template
from .slot_matcher import match_slots


def _run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    return result.stderr


def render_previs(timeline: dict, music: Path, output: Path) -> Path:
    target = output / "previs" / "music_slot_previs.mp4"
    target.parent.mkdir(parents=True, exist_ok=True)
    ass = target.with_suffix(".ass")
    lines = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720", "[V4+ Styles]",
             "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
             "Style: Default,Arial,40,&H00FFFFFF,&H000000FF,&H00111111,&H80000000,-1,0,0,0,100,100,0,0,1,2,1,5,30,30,30,1",
             "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    def stamp(v: float) -> str:
        h=int(v//3600); m=int(v%3600//60); s=v%60
        return f"{h}:{m:02}:{s:05.2f}"
    for i, slot in enumerate(timeline["slots"]):
        content = slot["content_request"]["preferred_types"][0]
        label = f"{slot['slot_id']}  {slot['duration']:.2f}s\\N{content} | {slot['music']['section']} | {slot['music']['anchor_in']} | E {slot['music']['energy']:.2f}"
        lines.append(f"Dialogue: 0,{stamp(slot['timeline_start'])},{stamp(slot['timeline_end'])},Default,,0,0,0,,{label}")
    ass.write_text("\n".join(lines)+"\n", encoding="utf-8-sig")
    escaped = str(ass.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    duration = timeline["duration"]
    _run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:duration={duration:.4f}",
          "-i", str(music), "-vf", f"hue=H=2*PI*t/12:s=1.1,subtitles=filename='{escaped}'",
          "-map", "0:v", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "25",
          "-c:a", "aac", "-b:a", "192k", "-t", f"{duration:.4f}", "-movflags", "+faststart", str(target)])
    return target


def render_edit(manifest: dict, music: Path, output: Path) -> tuple[Path, str]:
    work = output / "cache" / "music_video_v1_segments"; work.mkdir(parents=True, exist_ok=True)
    clips = []
    logs = []
    for i, shot in enumerate(manifest["shots"]):
        signature = hashlib.sha256(f"{shot['source']}|{shot['source_in']}|{shot['duration']}".encode()).hexdigest()[:10]
        clip = work / f"shot_{i+1:04}_{signature}.mp4"
        if not clip.exists():
            vf = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,fps=30,setpts=PTS-STARTPTS"
            logs.append(_run(["ffmpeg", "-y", "-ss", str(shot["source_in"]), "-i", shot["source"], "-t", str(shot["duration"]),
                              "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                              "-pix_fmt", "yuv420p", "-video_track_timescale", "90000", str(clip)]))
        clips.append(clip)
    concat_file = work / "concat.txt"
    concat_file.write_text("\n".join("file '"+str(x.resolve()).replace("'", "'\\''")+"'" for x in clips)+"\n", encoding="utf-8")
    video = work / "video_concat.mp4"
    logs.append(_run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-an", "-c", "copy", str(video)]))
    final = output / "final" / "music_video_v1.mp4"; final.parent.mkdir(parents=True, exist_ok=True)
    duration = manifest["duration"]
    video_filter = f"tpad=stop_mode=clone:stop_duration=1,trim=duration={duration:.4f},scale=1920:1080:flags=lanczos"
    logs.append(_run(["ffmpeg", "-y", "-i", str(video), "-i", str(music), "-vf", video_filter,
                      "-filter:a", "loudnorm=I=-16:TP=-1.5:LRA=11", "-map", "0:v:0", "-map", "1:a:0",
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "192k",
                      "-t", f"{duration:.4f}", "-movflags", "+faststart", str(final)]))
    return final, "\n".join(logs)


def render_review_reels(manifest: dict, output: Path) -> list[Path]:
    review = output / "dataset" / "review_reels"; review.mkdir(parents=True, exist_ok=True)
    work = output / "cache" / "music_video_v1_segments"
    indexed = list(enumerate(manifest["shots"], 1))
    groups = {"top_action": sorted(indexed, key=lambda x: -x[1]["score_breakdown"].get("motion_fit", 0)),
              "best_quality": sorted(indexed, key=lambda x: -x[1]["score_breakdown"].get("window", 0)),
              "source_diversity": indexed[::max(1, len(indexed)//8)],
              "rhythm_sample": indexed[::max(1, len(indexed)//10)]}
    outputs=[]
    for name, items in groups.items():
        clips=[]
        for i, shot in items[:10]:
            signature=hashlib.sha256(f"{shot['source']}|{shot['source_in']}|{shot['duration']}".encode()).hexdigest()[:10]
            candidate=work/f"shot_{i:04}_{signature}.mp4"
            if candidate.exists(): clips.append(candidate)
        listing=review/f"{name}.txt"
        listing.write_text("\n".join("file '"+str(x.resolve()).replace("'", "'\\''")+"'" for x in clips)+"\n",encoding="utf-8")
        target=review/f"{name}.mp4"
        _run(["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing),"-an","-c","copy",str(target)])
        outputs.append(target)
    return outputs


def _reports(output: Path, timeline: dict, dataset: dict, matches: dict, manifest: dict, final: Path | None) -> None:
    reports = output / "reports"; reports.mkdir(parents=True, exist_ok=True)
    durations = [x["duration"] for x in timeline["slots"]]
    roles = Counter(x["music"]["edit_role"] for x in timeline["slots"])
    (reports / "music_template_report.md").write_text(
        "# Music template report\n\n"+f"Track duration: {timeline['duration']:.3f}s  \nBPM: {timeline['bpm']:.3f}  \n"
        f"Slots: {len(durations)}; required: {sum(x['required'] for x in timeline['slots'])}; optional: {sum(not x['required'] for x in timeline['slots'])}  \n"
        f"Duration range: {min(durations):.3f}–{max(durations):.3f}s  \nRoles: {dict(roles)}\n", encoding="utf-8")
    modes = Counter(x["decode_mode"] for x in dataset["sources"])
    tags = Counter(t for x in dataset["moments"] for t in x["tags"])
    (reports / "footage_dataset_report.md").write_text(
        "# Footage dataset report\n\n"+f"Sources: {len(dataset['sources'])}; moments: {len(dataset['moments'])}  \n"
        f"Decode provenance: {dict(modes)}  \nTags: {dict(tags)}  \nMusic independent: true\n", encoding="utf-8")
    reuse = Counter(x["moment_id"] for x in matches["assignments"])
    (reports / "slot_match_report.md").write_text(
        "# Slot match report\n\n"+f"Assigned: {len(matches['assignments'])}/{len(timeline['slots'])}  \n"
        f"Unique moments: {len(reuse)}; max reuse: {max(reuse.values(), default=0)}  \nAlgorithm: {matches['algorithm']}  \nSeed: {matches['seed']}\n", encoding="utf-8")
    lines = ["# Final edit review", "", f"Duration: {manifest['duration']:.4f}s", "Source audio: music_only",
             f"Final: {final.resolve() if final else 'not rendered'}", "", "| FINAL TIME | SOURCE TIME | TYPE | SCORE | EFFECT |", "|---:|---:|---|---:|---|"]
    for x in manifest["shots"]:
        lines.append(f"| {x['timeline_in']:.3f}–{x['timeline_out']:.3f} | {x['source_in']:.3f}–{x['source_out']:.3f} | {','.join(x['matched_tags'])} | {x['compatibility_score']:.3f} | {x['transition_in']} |")
    (reports / "final_edit_review.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def execute(output: Path, music: Path, render: bool = True, samples: int = 8) -> dict:
    started = time.monotonic()
    timeline = build_music_template(music, output)
    previs = render_previs(timeline, music, output)
    dataset = build_dataset(output / "index.json", output / "analysis" / "proxy_registry.json", output, samples)
    atomic_json(output / "dataset" / "moments.json", {"moments": dataset["moments"]})
    matches = match_slots(timeline, dataset["moments"])
    effects = plan_effects(matches["assignments"], timeline["slots"])
    effect_by_id = {x["slot_id"]: x for x in effects}
    shots = [{**x, **effect_by_id[x["slot_id"]]} for x in matches["assignments"]]
    manifest = {"schema_version": "1.0", "edit_id": "music_video_v1", "duration": timeline["duration"],
                "music": str(music.resolve()), "source_audio_mode": "music_only", "seed": matches["seed"], "shots": shots}
    atomic_json(output / "timelines" / "slot_matches.json", matches)
    atomic_json(output / "timelines" / "effect_plan.json", {"registry": REGISTRY, "effects": effects})
    atomic_json(output / "timelines" / "edit_manifest.json", manifest)
    atomic_json(output / "timelines" / "render_plan.json", {"output": str((output/'final'/'music_video_v1.mp4').resolve()),
                "video": {"width": 1920, "height": 1080, "fps": 30, "codec": "h264"}, "audio": {"mode": "music_only", "codec": "aac"}, "shots": shots})
    final, render_log = None, ""
    if render:
        final, render_log = render_edit(manifest, music, output)
        render_review_reels(manifest, output)
    _reports(output, timeline, dataset, matches, manifest, final)
    (output / "logs").mkdir(parents=True, exist_ok=True)
    (output / "logs" / "music_video_v1.log").write_text(render_log+f"\nprocessing_seconds={time.monotonic()-started:.3f}\n", encoding="utf-8")
    return {"timeline": timeline, "dataset": dataset, "matches": matches, "manifest": manifest,
            "previs": str(previs), "final": str(final) if final else None}


def main(argv: list[str] | None = None) -> int:
    p=argparse.ArgumentParser(description="Music-first reusable moto dataset and slot edit engine")
    p.add_argument("command", choices=["all", "music", "dataset", "match"]); p.add_argument("--output", default="Result")
    p.add_argument("--music"); p.add_argument("--samples-per-source", type=int, default=8); p.add_argument("--no-render", action="store_true")
    a=p.parse_args(argv); output=Path(a.output); music=Path(a.music) if a.music else next(Path("music").glob("*.mp3"))
    if a.command == "all": result=execute(output,music,not a.no_render,a.samples_per_source); print(json.dumps({k:v for k,v in result.items() if k in ('previs','final')},ensure_ascii=False))
    elif a.command == "music": build_music_template(music,output)
    elif a.command == "dataset": build_dataset(output/"index.json",output/"analysis"/"proxy_registry.json",output,a.samples_per_source)
    else:
        timeline=json.loads((output/"timelines"/"music_slot_timeline.json").read_text(encoding="utf-8")); moments=json.loads((output/"dataset"/"moments.json").read_text(encoding="utf-8"))["moments"]
        atomic_json(output/"timelines"/"slot_matches.json",match_slots(timeline,moments))
    return 0


if __name__ == "__main__": raise SystemExit(main())
