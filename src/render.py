from __future__ import annotations

import subprocess
from pathlib import Path

from .models import Candidate


def export_clip(candidate: Candidate, output: Path, width: int = 1920, height: int = 1080) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-ss", f"{candidate.start:.3f}",
           "-t", f"{candidate.duration:.3f}", "-i", candidate.source, "-vf", vf,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(output)]
    subprocess.run(cmd, check=True)


def concat(clips: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    listing = output.parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips), encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(listing),
           "-c", "copy", "-movflags", "+faststart", str(output)]
    subprocess.run(cmd, check=True)

