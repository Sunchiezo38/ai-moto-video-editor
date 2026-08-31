# Active pipeline audit

The repository is being consolidated around `src.cli` and the typed product core in
`src/core` and `src/editorial`. The older `src.main`/research modules remain available
for compatibility but are not the product entry point.

## Active product path

`src.cli` → `src.core` contracts and `ArtifactStore` → `src.editorial` StoryBeat,
StoryPlan, exact matcher, benchmark and hard-cut render adapters.

## Legacy/research path

`main.py`, `story.py`, `dataset_engine.py`, `slot_matcher.py`, `music_video.py`,
`chronological_story_engine.py`, and versioned research analyzers are retained as
source evidence and regression fixtures; they are not imported by the product CLI.

## Known defects recorded from the confirmed audit

- `intent_for()` rotates content families with `index % 5`.
- matcher weights/penalties are declared but not all consumed.
- `source_window()` is not true Top-K exact subwindow search.
- chronological states expand ±35/40 seconds around ASR events.
- `story_importance` over-rates most story states versus ride action.
- `isolated_score()` bonuses any story state.
- chronological matching linearly targets elapsed story time.
- multi-cycle windows are directly penalized.
- `story_coherence` is not editorial coherence.
- `reverse_cycle_phase` and `unknown_chronology_shots` are placeholders.
- structural transitions force salience PASS.
- salience is not computed on selected boundary frames.
- temporal semantics can be copied from a DINO cluster peer.
- DINO benchmark uses old clusters as pseudo-ground-truth.
- modern modules are not integrated into `src.main`.
- README and pyproject are stale.

Frozen source evidence includes raw media, proxy/LRV, ASR, dense scan, Florence,
DINOv2, Farneback, Dataset v2.2 and music cut timestamps. Transitions are disabled.
