from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

import soundfile as sf


STEM_NAMES = ("vocals", "drums", "bass", "other")


class StemSeparator(ABC):
    name = "abstract"

    @abstractmethod
    def separate(self, source: Path, output_dir: Path) -> dict[str, Path]: ...


def stem_cache_key(source: Path, provider: str, model: str, settings: dict) -> str:
    digest = hashlib.sha256()
    digest.update(source.read_bytes())
    digest.update(json.dumps({"provider": provider, "model": model, "settings": settings}, sort_keys=True).encode())
    return digest.hexdigest()


def validate_stems(stems: dict[str, Path], source_duration: float, tolerance: float = 0.25) -> dict:
    result = {}
    for name in STEM_NAMES:
        path = stems[name]
        info = sf.info(path)
        if not path.exists() or path.stat().st_size == 0 or abs(info.duration - source_duration) > tolerance:
            raise ValueError(f"invalid {name} stem: {path}")
        result[name] = {"path": str(path.resolve()), "duration": info.duration, "sample_rate": info.samplerate,
                        "channels": info.channels, "bytes": path.stat().st_size}
    return result


class AudioSeparatorProvider(StemSeparator):
    name = "audio-separator"

    def __init__(self, model: str = "htdemucs_ft.yaml"):
        self.model = model

    def separate(self, source: Path, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        command = ["audio-separator", "--model_filename", self.model, "--output_format", "WAV",
                   "--output_dir", str(output_dir), "--model_file_dir", str(output_dir.parent / "separator_models"),
                   "--demucs_shifts", "1", "--demucs_overlap", "0.1", str(source)]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if completed.returncode:
            raise RuntimeError(completed.stderr[-4000:])
        found = {}
        for path in output_dir.glob("*.wav"):
            lower = path.stem.lower()
            for name in STEM_NAMES:
                if name in lower:
                    found[name] = path
        if set(found) != set(STEM_NAMES):
            raise RuntimeError(f"separator did not produce four stems: {sorted(found)}")
        return found


class DisabledProvider(StemSeparator):
    name = "disabled"

    def separate(self, source: Path, output_dir: Path) -> dict[str, Path]:
        raise RuntimeError("stem separation disabled")


def canonicalize_stems(raw_dir: Path, target_dir: Path, duration: float | None = None) -> dict[str, Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    found = {}
    for path in raw_dir.glob("*.wav"):
        for name in STEM_NAMES:
            if name in path.stem.lower():
                target = target_dir / f"{name}.wav"
                if duration is None:
                    if path.resolve() != target.resolve(): shutil.copy2(path, target)
                else:
                    audio, rate = sf.read(path, always_2d=True)
                    wanted = int(round(duration * rate))
                    if len(audio) < wanted:
                        raise RuntimeError(f"stem shorter than source: {path}")
                    sf.write(target, audio[:wanted], rate, subtype="PCM_16")
                found[name] = target
    if set(found) != set(STEM_NAMES):
        raise RuntimeError(f"missing raw stems: {sorted(found)}")
    return found
