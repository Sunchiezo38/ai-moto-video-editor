from __future__ import annotations
import subprocess
from pathlib import Path

def render_hard_cut(clips:list[Path], output:Path, *, music:Path|None=None, duration:float|None=None)->Path:
    """Concatenate clips with no transition filters or synthetic frames."""
    output.parent.mkdir(parents=True,exist_ok=True); listing=output.with_suffix(".concat.txt")
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips),encoding="utf-8")
    cmd=["ffmpeg","-y","-f","concat","-safe","0","-i",str(listing)]
    if music: cmd += ["-i",str(music),"-map","0:v","-map","1:a"]
    if duration is not None: cmd += ["-t",str(duration)]
    cmd += ["-c:v","copy","-c:a","aac",str(output)] if music else ["-c","copy",str(output)]
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return output
