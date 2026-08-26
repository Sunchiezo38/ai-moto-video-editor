from pathlib import Path

import numpy as np

from src.music_director_v2 import detect_drum_events, detect_vocal_phrases, direct_events, fuse_event_graph
from src.stem_separator import stem_cache_key


def test_stem_cache_key_changes_with_model_and_source(tmp_path: Path):
    source = tmp_path / "music.wav"; source.write_bytes(b"audio")
    a = stem_cache_key(source, "audio-separator", "model-a", {"overlap": .1})
    assert a == stem_cache_key(source, "audio-separator", "model-a", {"overlap": .1})
    assert a != stem_cache_key(source, "audio-separator", "model-b", {"overlap": .1})


def test_vocal_phrase_silence_phrase():
    sr = 22050
    tone = .4 * np.sin(2*np.pi*220*np.arange(sr)/sr)
    y = np.r_[tone, np.zeros(sr), tone]
    phrases = detect_vocal_phrases(y, sr)
    assert len(phrases) == 2
    assert phrases[0]["end"] < phrases[1]["start"]


def test_phrase_end_near_downbeat_fuses_to_major_anchor():
    graph = fuse_event_graph([1.0], [1.0], [], [{"start":.5,"end":.96}], [], [])
    fused = min(graph, key=lambda x: abs(x["time"]-1))
    assert fused["type"] == "MAJOR_CUT_ANCHOR"
    assert {x["source"] for x in fused["evidence"]} == {"meter", "vocals"}


def test_repeated_snare_does_not_create_endless_cuts():
    graph = [{"time":i*.25,"type":"MINOR_CUT_ANCHOR","salience":.7,
              "evidence":[{"source":"drums","type":"SNARE_LIKE","time":i*.25,"strength":.7}]} for i in range(20)]
    decisions = direct_events(graph, 5, [])
    assert not [x for x in decisions if x["decision"] == "CUT" and x["time"] > 0]
    assert [x for x in decisions if x["decision"] == "EFFECT_ONLY"]


def test_multistem_fusion_increases_salience():
    single=fuse_event_graph([],[],[],[],[{"time":1,"type":"IMPACT","strength":.7}],[])[0]
    multi=fuse_event_graph([],[],[],[{"start":.5,"end":1.02}],[{"time":1,"type":"IMPACT","strength":.7}],[])[-1]
    assert multi["salience"] > single["salience"]
