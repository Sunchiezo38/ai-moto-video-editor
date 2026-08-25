from __future__ import annotations

import math
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(slots=True)
class Word:
    start: float
    end: float
    word: str
    probability: float | None = None


@dataclass(slots=True)
class TranscriptSegment:
    id: str
    source: str
    start: float
    end: float
    text: str
    language: str
    words: list[Word] = field(default_factory=list)
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    confidence: float = 0.0
    accepted: bool = True
    rejection_reasons: list[str] = field(default_factory=list)

    def json(self) -> dict:
        value = asdict(self)
        value["words"] = [asdict(w) for w in self.words]
        return value


@dataclass(slots=True)
class TranscriptResult:
    source: str
    provider: str
    model: str
    device: str
    compute_type: str
    language: str
    duration: float
    processing_seconds: float
    segments: list[TranscriptSegment]

    def json(self) -> dict:
        value = asdict(self)
        value["segments"] = [s.json() for s in self.segments]
        value["rtf"] = self.processing_seconds / self.duration if self.duration else 0
        return value


class SpeechTranscriber(Protocol):
    def transcribe(self, source: Path, start: float = 0, end: float | None = None) -> TranscriptResult: ...


def repetition_ratio(text: str) -> float:
    tokens = re.findall(r"[\wа-яё]+", text.lower())
    if not tokens:
        return 1.0
    return 1.0 - len(set(tokens)) / len(tokens)


def validate_transcript(text: str, avg_logprob: float | None, no_speech_prob: float | None) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    words = re.findall(r"[\wа-яё]+", text.lower())
    meaningful = "".join(words)
    if len(meaningful) < 3:
        reasons.append("too_few_meaningful_characters")
    if no_speech_prob is not None and no_speech_prob > 0.72:
        reasons.append("high_no_speech_probability")
    if avg_logprob is not None and avg_logprob < -1.25:
        reasons.append("low_log_probability")
    if len(words) >= 5 and repetition_ratio(text) > 0.62:
        reasons.append("repetitive_transcript")
    return not reasons, reasons


def validate_segment(text: str, duration: float, avg_logprob: float | None,
                     no_speech_prob: float | None) -> tuple[bool, list[str]]:
    accepted, reasons = validate_transcript(text, avg_logprob, no_speech_prob)
    words = re.findall(r"[\wа-яё]+", text.lower())
    words_per_second = len(words) / max(duration, 0.001)
    if duration > 20 and words_per_second < 0.25:
        reasons.append("implausibly_sparse_long_segment")
    if duration > 60:
        reasons.append("segment_too_long_for_connected_speech")
    return not reasons, reasons


def merge_speech_ranges(ranges: list[tuple[float, float]], max_gap: float = 0.8) -> list[tuple[float, float]]:
    if not ranges:
        return []
    merged = [list(sorted(ranges)[0])]
    for start, end in sorted(ranges)[1:]:
        if start <= merged[-1][1] + max_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(float(a), float(b)) for a, b in merged]


def expand_range(start: float, end: float, source_duration: float, pre: float = 1.5,
                 post: float = 2.0, maximum: float = 45.0) -> tuple[float, float]:
    expanded_start, expanded_end = max(0, start - pre), min(source_duration, end + post)
    if expanded_end - expanded_start > maximum:
        expanded_end = expanded_start + maximum
    return expanded_start, expanded_end


class FasterWhisperProvider:
    def __init__(self, model: str = "small", language: str = "ru", device: str = "auto",
                 compute_type: str = "auto", download_root: Path | None = None, batch_size: int = 8):
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        self.model_name = model
        self.language = language
        self.download_root = download_root
        self.allow_runtime_cpu_fallback = device == "auto"
        self.batch_size = batch_size
        self.audio_cache = (download_root.parent / "audio") if download_root else Path("Result/cache/audio")
        if device == "auto":
            candidates = [("cuda", "float16"), ("cpu", "int8")]
        else:
            candidates = [(device, "int8" if device == "cpu" and compute_type == "auto" else compute_type)]
        error: Exception | None = None
        for selected_device, selected_compute in candidates:
            try:
                self.model = WhisperModel(model, device=selected_device, compute_type=selected_compute,
                                          download_root=str(download_root) if download_root else None)
                self.device, self.compute_type = selected_device, selected_compute
                self.pipeline = BatchedInferencePipeline(model=self.model)
                break
            except Exception as exc:
                error = exc
        else:
            raise RuntimeError(f"Unable to initialize faster-whisper: {error}")

    def transcribe(self, source: Path, start: float = 0, end: float | None = None,
                   batched: bool = True) -> TranscriptResult:
        began = time.monotonic()
        input_path = source
        timestamp_offset = 0.0
        if end is not None:
            from .io_utils import cache_key
            stat = source.stat()
            key = cache_key(str(source.resolve()), str(stat.st_size), str(stat.st_mtime_ns), f"{start:.3f}", f"{end:.3f}")
            self.audio_cache.mkdir(parents=True, exist_ok=True)
            input_path = self.audio_cache / f"{key}.flac"
            if not input_path.exists():
                temp = input_path.with_suffix(".tmp.flac")
                subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
                                "-ss", f"{start:.3f}", "-t", f"{end-start:.3f}", "-i", str(source),
                                "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "flac", str(temp)], check=True)
                temp.replace(input_path)
            timestamp_offset = start
        kwargs = dict(language=self.language, word_timestamps=True, vad_filter=True,
                      condition_on_previous_text=False, beam_size=5)
        if batched:
            segments_iter, info = self.pipeline.transcribe(str(input_path), batch_size=self.batch_size, **kwargs)
        else:
            segments_iter, info = self.model.transcribe(str(input_path), **kwargs)
        try:
            raw_segments = list(segments_iter)
        except RuntimeError as exc:
            if self.device != "cuda" or not self.allow_runtime_cpu_fallback:
                raise
            from faster_whisper import BatchedInferencePipeline, WhisperModel
            self.device, self.compute_type = "cpu", "int8"
            self.model = WhisperModel(self.model_name, device="cpu", compute_type="int8",
                                      download_root=str(self.download_root) if self.download_root else None)
            self.pipeline = BatchedInferencePipeline(model=self.model)
            if batched:
                segments_iter, info = self.pipeline.transcribe(str(input_path), batch_size=self.batch_size, **kwargs)
            else:
                segments_iter, info = self.model.transcribe(str(input_path), **kwargs)
            raw_segments = list(segments_iter)
        output: list[TranscriptSegment] = []
        for number, segment in enumerate(raw_segments):
            text = segment.text.strip()
            accepted, reasons = validate_segment(text, segment.end - segment.start,
                                                  segment.avg_logprob, segment.no_speech_prob)
            confidence = max(0.0, min(1.0, math.exp(segment.avg_logprob))) if segment.avg_logprob is not None else 0.0
            words = [Word(w.start + timestamp_offset, w.end + timestamp_offset, w.word, w.probability) for w in (segment.words or [])]
            output.append(TranscriptSegment(
                id=f"{source.stem}:{segment.start:.2f}:{number}", source=str(source.resolve()),
                start=segment.start + timestamp_offset, end=segment.end + timestamp_offset, text=text, language=info.language,
                words=words, avg_logprob=segment.avg_logprob, no_speech_prob=segment.no_speech_prob,
                confidence=confidence, accepted=accepted, rejection_reasons=reasons))
        duration = (end - start) if end is not None else float(info.duration)
        return TranscriptResult(str(source.resolve()), "faster-whisper", self.model_name, self.device,
                                self.compute_type, info.language, duration, time.monotonic() - began, output)
