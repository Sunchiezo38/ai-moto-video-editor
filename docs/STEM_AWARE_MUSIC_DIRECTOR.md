# Stem-aware Music Director v2

The v1 preview used a fixed percentage section map, a repeating beat-multiple slot pattern, and one continuous test-pattern identity. It could prove plumbing, but could not prove musical editing.

V2 treats music as evidence streams. `vocals` supplies activity and phrase boundaries; `drums` supplies kick/snare/percussion, impacts, and fill endings; `bass` supplies entries and weight changes; `other` plus the full mix supply texture and structural novelty. The `StemSeparator` interface isolates the local backend. The verified backend is audio-separator 0.44.5 with the four-stem `htdemucs_ft` model; outputs are cached outside source media and normalized to the exact source duration.

Events are fused inside a 120 ms window. Agreement between stems raises salience: a vocal phrase end near a drum impact/downbeat can become a major anchor. The event graph records all evidence so an editorial decision is explainable. Detection and direction are separate: anchors may produce CUT, HOLD, EFFECT_ONLY, or IGNORE. Repeated snares intentionally remain effect-only; fill endings, drops, section changes, and multi-source major anchors can cut. PRE_HIT and ON_HIT offsets are stored explicitly.

The clean previs uses a stable moving composition within every hold and a high-contrast full-frame identity reset at each hard cut. Text is not needed to see a cut. Diagnostic files share the exact music timebase.

Debug in this order:

1. Listen to `Result/music/debug/music_anchor_clicktrack.wav`. If clicks sound wrong, fix analysis.
2. Watch `Result/previs/music_rhythm_debug.mp4`. If pulses disagree with sound, fix time mapping.
3. Watch `Result/previs/music_director_previs_v2_clean.mp4`. If rhythm feels wrong, fix Director Policy.
4. Only after human approval, return to real footage matching.

Provider notes: All-In-One was not made mandatory because its Windows NATTEN/build chain is brittle on Python 3.12. The provider architecture permits it later. The archived facebookresearch/demucs repository is not a product dependency. Before distributing models commercially, review the exact downloaded model license and provenance independently of audio-separator's MIT code license.
