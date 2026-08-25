from __future__ import annotations

import subprocess
import json
import re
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
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "192k",
           "-movflags", "+faststart", str(output)]
    _log_command(output, cmd)
    subprocess.run(cmd, check=True)


def concat(clips: list[Path], output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    listing = output.parent / "concat.txt"
    listing.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips), encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-f", "concat", "-safe", "0", "-i", str(listing),
           "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-af", "aresample=48000:async=1:first_pts=0",
           "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output)]
    _log_command(output, cmd)
    run = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr_log = output.parent.parent / "logs" / "ffmpeg_concat.log"
    stderr_log.write_text(run.stderr, encoding="utf-8")
    return run.stderr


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


def parse_loudnorm(stderr: str) -> dict[str, float]:
    matches = re.findall(r"\{\s*\"input_i\"[\s\S]*?\}", stderr)
    if not matches:
        raise ValueError("FFmpeg loudnorm JSON was not found")
    raw = json.loads(matches[-1])
    keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset",
            "output_i", "output_tp", "output_lra", "output_thresh")
    return {key: float(raw[key]) for key in keys if key in raw}


def build_loudnorm_filter(measured: dict[str, float], target_i: float = -16,
                          target_tp: float = -1.5, target_lra: float = 11) -> str:
    return (f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:"
            f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
            f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']}:linear=true:print_format=json")


def loudnorm_two_pass(source: Path, output: Path, target_i: float = -16,
                      target_tp: float = -1.5, target_lra: float = 11) -> dict:
    pass1_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    pass1 = ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(source), "-map", "0:a:0",
             "-af", pass1_filter, "-f", "null", "-"]
    _log_command(output, pass1)
    measured_run = subprocess.run(pass1, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    measured = parse_loudnorm(measured_run.stderr)
    pass2_filter = build_loudnorm_filter(measured, target_i, target_tp, target_lra)
    pass2 = ["ffmpeg", "-y", "-hide_banner", "-nostdin", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0",
             "-c:v", "copy", "-af", pass2_filter, "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", str(output)]
    _log_command(output, pass2)
    applied = subprocess.run(pass2, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    after = parse_loudnorm(applied.stderr)
    return {"target_i": target_i, "target_tp": target_tp, "target_lra": target_lra,
            "pass1": measured, "pass2_output": after}
