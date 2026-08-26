from src.multistem_decision_fusion import decide_edit_action, run_state_machine


CONFIG={"weights":{"section_boundary":1,"drop":1,"vocal_phrase_end":.9,"drum_fill_end":.75,"downbeat":.55,"drum_impact":.45,"bass_entry":.35,"texture_change":.45,"multistem_agreement":.8},
        "normal_min_shot_seconds":1.0,"preferred_min_shot_seconds":1.3,"intro_max_shot_seconds":3.0,"effect_refractory_seconds":.40,"max_effects_per_second":2.2}


def cand(t, evidence, stems=1, cid="c"):
    base={k:{"present":False,"strength":0} for k in ("section_boundary","drop","vocal_phrase_end","drum_fill_end","downbeat","drum_impact","bass_entry","texture_change")}
    for key,value in evidence.items(): base[key]={"present":True,"strength":value,"time":t,"source":"drums"}
    return {"candidate_id":cid,"time":t,"context":{"section":"s","functional_role":"GROOVE"},"evidence":base,
            "multistem_agreement_score":min(1,stems/4),"supporting_stem_count":stems,"supporting_evidence_count":len(evidence),"supporting_stems":[],"raw_evidence":[]}


def state(age=2,vocal=False,end=False):
    return {"last_cut_time":2-age,"last_effect_time":-99,"vocal_active":vocal,"near_vocal_end":end,"same_reason_repeat":False}


def test_pure_decision_is_deterministic_and_no_mutation():
    c=cand(2,{"vocal_phrase_end":.9,"downbeat":.9,"drum_impact":.8},3); s=state()
    before=s.copy(); a=decide_edit_action(c,s,CONFIG); b=decide_edit_action(c,s,CONFIG)
    assert a==b and s==before and a["action"]=="CUT"


def test_snare_inside_vocal_is_effect_not_cut():
    c=cand(2,{"snare":.95},1); result=decide_edit_action(c,state(.8,True,False),CONFIG)
    assert result["action"]=="EFFECT_ONLY"


def test_build_bass_section_is_transition():
    c=cand(3,{"section_boundary":.9,"build_peak":.95,"bass_entry":.95,"drum_impact":.9},3)
    assert decide_edit_action(c,state(2),CONFIG)["action"]=="TRANSITION"


def test_random_percussion_is_not_cut():
    assert decide_edit_action(cand(2,{"percussion":.7},1),state(2),CONFIG)["action"] in {"EFFECT_ONLY","IGNORE"}


def test_dense_fill_has_one_cut_at_fill_end():
    candidates=[cand(.5+i*.2,{"drum_impact":.8},1,str(i)) for i in range(7)]
    candidates.append(cand(2.1,{"drum_fill_end":.9,"downbeat":.8,"drum_impact":.8},2,"end"))
    timeline,_=run_state_machine(candidates,[],CONFIG,3)
    assert sum(x["action"] in {"CUT","TRANSITION"} for x in timeline)<=1


def test_intro_policy_has_no_shot_over_three_seconds():
    candidates=[cand(2.4,{"pacing":.8},1,"a"),cand(4.8,{"pacing":.8},1,"b"),cand(7.0,{"section_boundary":.9},1,"c")]
    timeline,_=run_state_machine(candidates,[],CONFIG,7)
    cuts=[0]+[x["time"] for x in timeline if x["action"] in {"CUT","TRANSITION"}]+[7]
    assert max(b-a for a,b in zip(cuts,cuts[1:]))<=3.0


def test_weak_beat_is_ignored():
    assert decide_edit_action(cand(2,{"beat":.5},1),state(2),CONFIG)["action"]=="IGNORE"
