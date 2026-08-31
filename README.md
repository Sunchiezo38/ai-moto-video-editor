# AI Moto Video Editor

## Product core

The active product entry point is a single resumable CLI:

```text
python -m src.cli ingest|analyze|story|music|plan|render|benchmark|run
```

Contracts and artifact paths live in `src/core`; event-driven editorial planning is
in `src/editorial`. Raw source media is read-only. Run `python -m src.cli benchmark` to
create the human-label template and review CSV; `AUTO_SHOT_KEEP_RATE` is unavailable
until a human reviews the generated shots.

Production-oriented, resumable CLI pipeline that turns long action-camera footage from a motorcycle courier's workday into a chronological 16:9 delivery vlog. The semantic development build performs safe read-only ingest, FFprobe metadata indexing, independent full-audio ASR, lexical/context semantics, scene analysis, explainable multimodal scoring and deduplication, story selection, music analysis, VAD-driven ducking, and final rendering.

## Requirements

- Python 3.11+
- FFmpeg and FFprobe on `PATH`
- `faster-whisper`, `librosa`, and NumPy (installed with the project)
- Optional NVIDIA GPU; ASR falls back to CPU int8 if CUDA runtime libraries are unavailable

No Python runtime packages are required. Install development tools with `pip install -e .[dev]`.

## Usage

```powershell
python -m src.main --mode scan --input "G:\DCIM\Camera01"
python -m src.main --mode full --input "G:\DCIM\Camera01" --file "VID_20260819_165618_10_020.mp4" --target-duration 0.5 --max-source-minutes 1
python -m src.main --mode full --input "G:\DCIM\Camera01" --file "VID_20260819_160215_10_016.mp4" --music-dir music --target-duration 3 --asr-model small --resume
python -m src.main --mode speech-index --input "G:\DCIM\Camera01" --asr-model small --asr-device cpu --resume
python -m src.main --mode proxy-registry --input "G:\DCIM\Camera01"
```

Development safety flags include `--limit`, `--file`, and `--max-source-minutes`. The input directory is never written to; output defaults to `Result/`. Use `--resume` to reuse analysis and rendered selects.

Outputs include speech regions, timestamped transcripts, semantics, candidates, music analysis, editable JSON/readable timelines, selects, logs, an automatic review, and `final/final_video.mp4`. Music is mixed under source audio with a deterministic soft duck envelope and is not blindly looped.

## Architecture and limitations

Stages are deliberately separable: ingest → speech/video signals → semantics → candidates/dedup → story → music policy → render → validation. Speech comes from faster-whisper VAD/ASR independently of visual candidates; nonsilent audio remains only a cheap visual-branch signal. Semantic labels are conservative context signals, not factual guarantees. Current limitations include navigation-prompt confusion, no diarization or VLM provider, and no full-day benchmark. If `music/` is empty, original audio is preserved.

## Production analysis

`speech-index` scans audio for the complete shift with per-source cache files, batched CPU inference, targeted non-batched fallback, a trailing speech scan, word-timestamp atomization, navigation separation, and delivery semantics. It writes `speech_index.json` and `speech_semantics_global.json`. Renderer/music changes do not invalidate ASR; changing the ASR model does.

`proxy-registry` maps LRV files conservatively. Naming and duration alone produce only `probable`; proxy use remains disabled unless 10/50/90% visual alignment passes. The registry also stores a measured equal-range MP4/LRV sparse-decode benchmark.

Final rendering normalizes intermediate audio to AAC stereo 48 kHz with regenerated timestamps, rejects non-monotonic DTS warnings, and applies measured two-pass EBU R128 loudnorm. Human-review, story-diagnostic, performance, command, and validation reports are written under `Result/`.
