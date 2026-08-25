# AI Moto Video Editor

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
```

Development safety flags include `--limit`, `--file`, and `--max-source-minutes`. The input directory is never written to; output defaults to `Result/`. Use `--resume` to reuse analysis and rendered selects.

Outputs include speech regions, timestamped transcripts, semantics, candidates, music analysis, editable JSON/readable timelines, selects, logs, an automatic review, and `final/final_video.mp4`. Music is mixed under source audio with a deterministic soft duck envelope and is not blindly looped.

## Architecture and limitations

Stages are deliberately separable: ingest → speech/video signals → semantics → candidates/dedup → story → music policy → render → validation. Speech comes from faster-whisper VAD/ASR independently of visual candidates; nonsilent audio remains only a cheap visual-branch signal. Semantic labels are conservative context signals, not factual guarantees. Current limitations include navigation-prompt confusion, no diarization or VLM provider, and no full-day benchmark. If `music/` is empty, original audio is preserved.
