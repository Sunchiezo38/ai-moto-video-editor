# Legacy and research modules

This directory documents the compatibility surface. The active production path is
`python -m src.cli` and does not import the v0.4 routes. Historical modules remain in
`src/` temporarily so cached artifacts and regression tests continue to work.

Do not add new features to `main.py`, `story.py`, `dataset_engine.py`, `slot_matcher.py`
or `music_video.py`; migrate required behavior into `src/core` or `src/editorial`.
