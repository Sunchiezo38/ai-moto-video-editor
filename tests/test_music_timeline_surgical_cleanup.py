from src.music_timeline_surgical_cleanup import (DIFF_COLUMNS, diversify_motifs, motif_cost,
    protected_cut_times, retarget_mid_vocal, semantic_weak_cleanup, split_unjustified_shot)
from src.music_editor_review_gate import CUT_COLUMNS, cut_qa


def test_protected_ok_cuts_remain_stable():
    assert protected_cut_times([{"time":"2.4","qa_flag":"OK"},{"time":"4","qa_flag":"WEAK_SUPPORT"}])=={2.4}


def test_weak_cut_repair_deterministic():
    rows=[{"primary_reason":"VOCAL_PHRASE_END","qa_flag":"WEAK_SUPPORT"}]
    assert semantic_weak_cleanup(rows)==semantic_weak_cleanup([{"primary_reason":"VOCAL_PHRASE_END","qa_flag":"WEAK_SUPPORT"}])


def test_mid_vocal_cut_can_retarget_to_phrase_end():
    cut={"time":2,"primary_reason":"PACING_PLANNED"}; vocals=[{"start":1,"end":2.5}]
    moved=retarget_mid_vocal(cut,vocals,[]); assert moved["time"]==2.5 and moved["primary_reason"]=="VOCAL_PHRASE_END"


def test_long_unjustified_shot_gets_split():
    cuts=split_unjustified_shot(0,10,[],[]); assert len(cuts)>=2 and all(x["primary_reason"]=="PACING_PLANNED" for x in cuts)


def test_justified_short_hold_remains_intact():
    assert split_unjustified_shot(0,4,[],[])==[]


def test_motif_repetition_cost_and_diversity_work():
    assert motif_cost("X",["X","X"],4)["total"]>3
    phrases=[{"phrase_id":f"p{i}","motif":"VOCAL_HOLD_RELEASE","edit_role":"VOCAL_HOLD_RELEASE"} for i in range(4)]
    out=diversify_motifs(phrases); assert sum(a["motif"]==b["motif"] for a,b in zip(out,out[1:]))<=1


def test_flagged_fill_semantic_support_preserves_clean_fills():
    rows=[{"primary_reason":"DRUM_FILL_END","qa_flag":"WEAK_SUPPORT"},{"primary_reason":"DOWNBEAT","qa_flag":"OK"}]
    out=semantic_weak_cleanup(rows); assert out[0]["qa_flag"]=="OK" and out[1]["qa_flag"]=="OK"


def test_cut_diff_schema():
    assert DIFF_COLUMNS==["index","old_time","new_time","delta_ms","old_reason","new_reason","old_support_families","new_support_families","action","changed","qa_before","qa_after"]


def test_v8_qa_generation_schema():
    phrases=[{"phrase_id":"p","start":0,"end":3,"motif":"LONG_HOLD"}]
    cuts=[{"time":2,"phrase_id":"p","motif":"LONG_HOLD","primary_reason":"PACING_PLANNED","support_families":[],"music_anchored":False,"score":0,"transition":"HARD_CUT"}]
    rows=semantic_weak_cleanup(cut_qa(cuts,phrases,[],[],[],[])); assert list(rows[0])==CUT_COLUMNS
