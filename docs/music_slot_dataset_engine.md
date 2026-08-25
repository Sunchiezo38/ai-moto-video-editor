# Music-first slot and footage dataset engine

The system has three independent stages: a song becomes a reusable slot timeline; raw footage becomes a song-independent moment dataset; the matcher binds exact-duration subwindows only after both exist.

Run the complete MVP:

```powershell
python -m src.music_video all --output Result
```

Individual resumable contracts:

```powershell
python -m src.music_video music
python -m src.music_video dataset --samples-per-source 8
python -m src.music_video match
```

The dataset records source fingerprints, analyzer and feature versions, configuration hash, proxy provenance, framing and camera-adjustment signals, action apexes, multi-duration windows, and human-readable JSON. Music and effect changes do not invalidate it. Visual analyzer changes invalidate only their feature layer.

LRV files are used only when the proxy registry marks a pair `proxy_safe`; every other source is sparsely decoded from the original. The source volume is read-only. Semantic action labels are low-confidence heuristic inferences, not factual claims.

The final manifest is deterministic and defaults to music-only audio and hard cuts. The renderer normalizes every source window to a common 16:9 H.264 timebase before concatenation, then maps only the music track.
