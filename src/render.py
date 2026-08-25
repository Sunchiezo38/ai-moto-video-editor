from __future__ import annotations

import subprocess
from pathlib import Path

from .models import Candidate
from .audio_mix import duck_volume_expression


def _log_command(output: Path, command: list[str]) -> None:
    root = output.parent.parent
    log = root / "logs" / "ffmpeg_commands.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(subprocess.list2cmdline(command) + "\n")


def export_clip(candidate: Candidate, output: Path, width: int = 1920, height: int = 1080) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-ss", f"{candidate.start:.3f}",
           "-t", f"{candidate.duration:.3f}", "-i", candidate.source, "-vf", vf,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(output)]
    _log_command(output, cmd)
    subprocess.run(cmd, check=True)


def concat(clips: list[Path], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    listing = output.parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips), encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(listing),
           "-c", "copy", "-movflags", "+faststart", str(output)]
    _log_command(output, cmd)
    subprocess.run(cmd, check=True)


def mix_music(source_video: Path, music: Path, output: Path, speech_regions: list[tuple[float, float]],
              normal_db: float = -12, dialogue_db: float = -26) -> list[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    expression = duck_volume_expression(speech_regions, normal_db, dialogue_db)
    filters = f"[1:a]volume='{expression}':eval=frame[m];[0:a][m]amix=inputs=2:duration=first:normalize=0[a]"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-i", str(source_video), "-i", str(music),
           "-filter_complex", filters, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]
    _log_command(output, cmd)
    subprocess.run(cmd, check=True)
    return cmd
