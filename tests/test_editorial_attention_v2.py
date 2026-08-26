import numpy as np

from src.editorial_attention_v2 import (build_variant, compute_attention, decide_edit_action,
    pathology_validation, retarget_cuts, spam_metrics, transition_records)


CONFIG={"attention_weights":{"structural":.24,"multifamily":.18,"phrase":.15,"local_novelty":.18,"energy_change":.08,"section_role":.07,"rarity":.1},
        "thresholds":{"a1":.16,"a2":.30,"a3":.55,"a4":.82},"variants":{"balanced":{"visible_per_minute":25,"special_per_minute":8,"subtle_refractory":.3,"visible_refractory":.6,"special_refractory":2,"transition_refractory":5}}}


def candidate(i,time,strength=.7,source="drums",typ="SNARE_LIKE"):
    return {"candidate_id":f"c{i}","time":time,"context":{"section":"s","functional_role":"GROOVE"},"raw_evidence":[{"source":source,"type":typ,"time":time,"strength":strength}],"evidence":{},"multistem_agreement_score":.25}


def test_repeated_snare_attention_decays():
    items=[candidate(i,i*.5) for i in range(12)]; out=compute_attention(items,CONFIG)
    assert out[-1]["attention_score"] < out[0]["attention_score"]


def test_first_event_after_silence_has_novelty_bonus():
    items=[candidate(0,0,.3),candidate(1,10,.9)]; out=compute_attention(items,CONFIG)
    assert out[1]["local_novelty"]["relative_peak_strength"] > out[0]["local_novelty"]["relative_peak_strength"]


def test_multifamily_convergence_raises_attention():
    one=candidate(0,1); multi=candidate(1,4); multi["raw_evidence"] += [{"source":"vocals","type":"VOCAL_PHRASE_END","time":4,"strength":.8},{"source":"bass","type":"BASS_ENTRY","time":4,"strength":.8}]
    out=compute_attention([one,multi],CONFIG)
    assert out[1]["attention_score"]>out[0]["attention_score"] and out[1]["support_family_count"]==3


def test_weak_single_family_stays_low_attention():
    result=compute_attention([candidate(0,1,.25)],CONFIG)[0]
    assert result["attention_level"] in {"A0","A1"}


def test_attention_decision_is_pure_and_deterministic():
    c=compute_attention([candidate(0,2,.9)],CONFIG)[0]; state={"last_cut_time":0,"last_visual_response_time":0,"visible_refractory":.6,"subtle_refractory":.3,"visible_budget_remaining":5,"transition_budget_remaining":2,"vocal_active":False}
    before=state.copy(); assert decide_edit_action(c,state,CONFIG)==decide_edit_action(c,state,CONFIG) and state==before


def test_dense_effects_respect_budget_and_refractory():
    items=compute_attention([candidate(i,i*.1,.9) for i in range(100)],CONFIG); timeline,_=build_variant(items,[],"balanced",CONFIG,10)
    visible=[x for x in timeline if x["action"]=="VISIBLE_EFFECT"]
    assert len(visible)<=4 and all(b["time"]-a["time"]>=.6 for a,b in zip(visible,visible[1:]))


def test_weak_cut_retargets_to_nearby_multifamily_candidate():
    weak=compute_attention([candidate(0,1,.5),candidate(1,1.3,.9)],CONFIG); weak[1]["raw_evidence"].append({"source":"vocals","type":"VOCAL_PHRASE_END","time":1.3,"strength":.9}); weak=compute_attention(weak,CONFIG)
    cuts,changes=retarget_cuts([{"candidate_id":"c0","time":1,"action":"CUT","reason":["SNARE"]}],weak)
    assert changes and cuts[0]["candidate_id"]=="c1"


def test_drop_transition_peak_aligns_to_anchor():
    cuts=[{"time":5,"action":"TRANSITION","transition":"WHITE_FLASH"}]; record=transition_records(cuts)[0]
    assert record["visual_peak"]==record["anchor_time"] and record["peak_alignment_frames"]==0


def test_stable_groove_is_not_transition():
    c=compute_attention([candidate(0,2,.5)],CONFIG)[0]; state={"last_cut_time":0,"last_visual_response_time":0,"visible_refractory":.6,"subtle_refractory":.3,"visible_budget_remaining":5,"transition_budget_remaining":2,"vocal_active":False}
    assert decide_edit_action(c,state,CONFIG)["action"]!="TRANSITION"


def test_old_148_effect_fixture_fails():
    result=pathology_validation(); assert result["actual"]=="FAIL" and not result["passed"]


def test_spam_validation_rejects_78_per_minute():
    timeline=[{"time":i*113.737/148,"action":"VISIBLE_EFFECT","effect":"X","attention_level":"A2"} for i in range(148)]
    result=spam_metrics(timeline,113.737,[{"section_id":"s","start":0,"end":113.737}],"balanced")
    assert not result["passed"] and result["visible_effects_per_minute"]>70


def test_section_only_strong_event_is_a4():
    c=candidate(0,2,.95,"structure","SECTION_START"); result=compute_attention([c],CONFIG)[0]
    assert result["attention_level"]=="A4"
