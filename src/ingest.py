from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .models import MediaFile, fps_value


SUPPORTED = {".mp4", ".mov", ".mkv"}


def discover(folder: Path, limit: int | None = None, one_file: str | None = None) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED)
    if one_file:
        files = [p for p in files if p.name.lower() == Path(one_file).name.lower()]
    if limit is not None:
        files = files[:limit]
    return files


def probe(path: Path) -> MediaFile:
    command = ["ffprobe", "-v", "error", "-show_entries",
               "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate",
               "-of", "json", str(path)]
    result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
    data = json.loads(result.stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    stat = path.stat()
    return MediaFile(
        path=str(path.resolve()), name=path.name, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
        duration=float(data["format"]["duration"]), width=int(video.get("width", 0)),
        height=int(video.get("height", 0)), fps=fps_value(video.get("r_frame_rate", "0/0")),
        video_codec=video.get("codec_name", "unknown"),
        audio_codec=audio.get("codec_name") if audio else None,
    )


def map_lrv(media: MediaFile) -> str | None:
    path = Path(media.path)
    expected = path.with_name(path.name.replace("VID_", "LRV_").replace("_10_", "_11_")).with_suffix(".lrv")
    if expected.exists() and expected.stat().st_size > 0:
        return str(expected.resolve())
    return None

