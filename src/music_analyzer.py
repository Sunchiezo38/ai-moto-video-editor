from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg"}


@dataclass(slots=True)
class MusicAnalysis:
    path: str
    duration: float
    sample_rate: int
    bpm: float
    beats: list[float]
    onsets: list[float]
    rms_times: list[float]
    rms_normalized: list[float]
    energy_valleys: list[dict]
    backend: str = "librosa"

    def json(self) -> dict:
        return asdict(self)


def discover_music(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS) if folder.is_dir() else []


def energy_valleys(values: list[float]) -> list[dict]:
    if not values:
        return []
    array = np.nan_to_num(np.asarray(values, dtype=float), nan=1.0, posinf=1.0, neginf=0.0)
    maximum = max(float(array.max()), 1e-9)
    relative = array / maximum
    for tier, threshold in ((1, 0.22), (2, 0.38), (3, 0.55)):
        indices = [int(i) for i in np.where(relative <= threshold)[0]]
        if indices:
            return [{"index": i, "relative_energy": round(float(relative[i]), 4), "tier": tier} for i in indices]
    index = int(np.argmin(relative))
    return [{"index": index, "relative_energy": round(float(relative[index]), 4), "tier": 4}]


def analyze_music(path: Path) -> MusicAnalysis:
    y, sr = librosa.load(path, sr=22050, mono=True)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)
    normalized = rms / max(float(np.max(rms)), 1e-9)
    valleys = energy_valleys(normalized.tolist())
    for value in valleys:
        value["time"] = round(float(times[value["index"]]), 4)
    return MusicAnalysis(str(path.resolve()), len(y) / sr, sr, round(float(np.asarray(tempo).reshape(-1)[0]), 3),
                         librosa.frames_to_time(beat_frames, sr=sr).round(4).tolist(),
                         librosa.frames_to_time(onset_frames, sr=sr).round(4).tolist(),
                         times.round(4).tolist(), normalized.round(5).tolist(), valleys)


def snap_to_beat(time_value: float, beats: list[float], max_distance: float, speech_present: bool) -> tuple[float, int]:
    if speech_present or not beats:
        return time_value, 0
    nearest = min(beats, key=lambda beat: abs(beat - time_value))
    delta = nearest - time_value
    return (nearest, round(delta * 1000)) if abs(delta) <= max_distance else (time_value, 0)
