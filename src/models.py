from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class MediaFile:
    path: str
    name: str
    size: int
    mtime_ns: int
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None
    proxy_path: str | None = None

    @property
    def identity(self) -> str:
        return f"{self.path}|{self.size}|{self.mtime_ns}"

    def json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Interval:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class Candidate:
    source: str
    source_name: str
    start: float
    end: float
    score: float
    reasons: list[str] = field(default_factory=list)
    speech_regions: list[dict[str, float]] = field(default_factory=list)
    event_type: str = "unknown_interesting"
    tags: list[str] = field(default_factory=list)
    score_breakdown: dict[str, float] = field(default_factory=dict)
    transcript_refs: list[str] = field(default_factory=list)
    auto_reason: str = ""
    auto_score_version: str = "content_score_v2"
    user_rating: str | None = None
    user_score: int | None = None
    user_note: str | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    def json(self) -> dict[str, Any]:
        return asdict(self)


def fps_value(raw: str) -> float:
    if not raw or raw == "0/0":
        return 0.0
    if "/" in raw:
        a, b = raw.split("/", 1)
        return float(a) / float(b)
    return float(raw)
