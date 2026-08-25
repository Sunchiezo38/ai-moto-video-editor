from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .models import Interval


_SILENCE_START = re.compile(r"silence_start: ([0-9.]+)")
_SILENCE_END = re.compile(r"silence_end: ([0-9.]+)")
_PTS = re.compile(r"pts_time:([0-9.]+)")


def _bounded_args(start: float | None, duration: float | None) -> list[str]:
    args: list[str] = []
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    return args


def detect_nonsilent(path: Path, total: float, start: float | None = None,
                     duration: float | None = None, silence_db: int = -38) -> list[Interval]:
    span = min(total - (start or 0), duration or total)
    cmd = ["ffmpeg", "-hide_banner", "-nostdin"] + _bounded_args(start, duration) + [
        "-i", str(path), "-vn", "-af", f"silencedetect=noise={silence_db}dB:d=0.6", "-f", "null", "-"]
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode != 0:
        return []
    silences: list[Interval] = []
    pending: float | None = None
    for line in run.stderr.splitlines():
        if match := _SILENCE_START.search(line):
            pending = float(match.group(1))
        elif match := _SILENCE_END.search(line):
            silences.append(Interval(pending or 0.0, float(match.group(1))))
            pending = None
    if pending is not None:
        silences.append(Interval(pending, span))
    nonsilent: list[Interval] = []
    cursor = 0.0
    for silence in silences:
        if silence.start > cursor:
            nonsilent.append(Interval(cursor, silence.start))
        cursor = max(cursor, silence.end)
    if cursor < span:
        nonsilent.append(Interval(cursor, span))
    return [i for i in nonsilent if i.duration >= 0.25]


def detect_scenes(path: Path, start: float | None = None, duration: float | None = None,
                  threshold: float = 0.25) -> list[float]:
    cmd = ["ffmpeg", "-hide_banner", "-nostdin"] + _bounded_args(start, duration) + [
        "-i", str(path), "-an", "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode != 0:
        return []
    return [float(m.group(1)) for line in run.stderr.splitlines() if (m := _PTS.search(line))]

