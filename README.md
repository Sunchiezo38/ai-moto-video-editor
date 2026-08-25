# AI Moto Video Editor

Production-oriented, resumable CLI pipeline that turns long action-camera footage from a motorcycle courier's workday into a chronological 16:9 delivery vlog. The current development build performs safe read-only ingest, FFprobe metadata indexing, audio-activity and scene-change analysis, explainable candidate scoring, story selection, select exports, timeline persistence, and a final MP4 render.

## Requirements

- Python 3.11+
- FFmpeg and FFprobe on `PATH`
- Optional NVIDIA GPU for future accelerated analysis/rendering

No Python runtime packages are required. Install development tools with `pip install -e .[dev]`.

## Usage

```powershell
python -m src.main --mode scan --input "G:\DCIM\Camera01"
python -m src.main --mode full --input "G:\DCIM\Camera01" --file "VID_20260819_165618_10_020.mp4" --target-duration 0.5 --max-source-minutes 1
```

Development safety flags include `--limit`, `--file`, and `--max-source-minutes`. The input directory is never written to; output defaults to `Result/`. Use `--resume` to reuse analysis and rendered selects.

Outputs include `index.json`, `analysis/candidates.json`, `timelines/final_timeline.json`, `selects/*.mp4`, and `final/final_video.mp4`. All editing decisions remain inspectable JSON.

## Architecture and limitations

Stages are deliberately separable: ingest → signals → candidates → story → render → validation. Current scoring is a transparent baseline based on audio activity and scene changes; speech recognition, semantic event classification, music analysis/ducking, richer deduplication, and personalized ranking remain roadmap work. Nonsilent audio is not yet equivalent to verified speech. If `music/` is empty, original audio is preserved without invented soundtrack.

