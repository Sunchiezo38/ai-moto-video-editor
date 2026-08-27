from src.phrase_edit_planner import (assign_role, choose_candidate, choose_effect,
    motif_windows, plan_transition, select_motif, transition_filter)


def phrase(**kw):
    p={"phrase_id":"p1","start":0,"end":8,"duration":8,"bars":4,"section_role":"GROOVE","functional_role":"GROOVE","vocal_density":0,"drum_density":2,"bass_energy":.2,"energy":.5,"energy_slope":0,"novelty":.2,"drop_proximity":99,"drop_at_start":False,"vocal_end_near_end":False}
    p.update(kw); return p


def candidate(time,typ="DOWNBEAT",families=2,attention=.7):
    return {"candidate_id":str(time),"time":time,"attention_score":attention,"support_family_count":families,"support_families":["DRUM"]*families,"local_novelty":{"local_percentile":.8},"raw_evidence":[{"type":typ}]}


def test_phrase_roles_and_motifs_are_deterministic():
    p=phrase(vocal_density=.7,vocal_end_near_end=True)
    assert assign_role(p)==assign_role(p)=="VOCAL_HOLD_RELEASE"
    p["edit_role"]=assign_role(p); assert select_motif(p)==select_motif(p)


def test_motif_repetition_is_penalized():
    p=phrase(edit_role="GROOVE_STEADY")
    motif,penalty=select_motif(p,"TWO_TWO"); assert motif!="TWO_TWO" and penalty>0


def test_vocal_heavy_phrase_chooses_hold_and_end_window():
    p=phrase(vocal_density=.7,vocal_end_near_end=True); p["edit_role"]=assign_role(p); p["motif"]="VOCAL_HOLD_RELEASE"
    assert p["edit_role"]=="VOCAL_HOLD_RELEASE" and motif_windows(p)[0]["center"]>7.5


def test_midphrase_snare_does_not_cut_in_vocal_phrase():
    p=phrase(edit_role="VOCAL_HOLD_RELEASE"); w={"start":3,"center":4,"end":5}
    assert choose_candidate(w,[candidate(4,"SNARE_LIKE")],p)["primary_reason"]=="PACING_PLANNED"


def test_fill_creates_end_window_and_no_cut_per_hit():
    p=phrase(edit_role="GROOVE_STEADY",motif="FILL_RELEASE")
    windows=motif_windows(p); assert len(windows)==1 and windows[0]["center"]>7.5


def test_build_accelerates_and_predrop_decreases_activity():
    p=phrase(edit_role="BUILD_ACCELERATE",motif="BUILD"); positions=[w["motif_position_bars"] for w in motif_windows(p)]
    assert positions==[2,3,3.5]
    predrop=phrase(edit_role="PREDROP_HOLD",motif="PREDROP"); assert len(motif_windows(predrop))==1


def test_drop_reset_and_readable_template():
    p=phrase(edit_role="DROP_RESET",motif="DROP_RESET",drop_at_start=True)
    assert motif_windows(p)[0]["center"]==0


def test_strongest_candidate_inside_window_selected_and_fallback_honest():
    p=phrase(edit_role="GROOVE_STEADY"); w={"start":3,"center":4,"end":5}
    assert choose_candidate(w,[candidate(3.9,attention=.4),candidate(4.1,attention=.9)],p)["candidate_id"]=="4.1"
    result=choose_candidate(w,[],p); assert result["primary_reason"]=="PACING_PLANNED" and not result["music_anchored"]


def test_effect_memory_reduces_repetition_without_randomness():
    c=candidate(1,"SNARE_LIKE"); first=choose_effect(c,[]); second=choose_effect(c,[first[0]])
    assert first[0]=="BRIGHTNESS_PULSE" and second[0]!="BRIGHTNESS_PULSE" and second==choose_effect(c,[first[0]])


def test_transition_uses_role_relation_budget_and_boundary_treatment():
    tr=plan_transition("BUILD_ACCELERATE","DROP_RESET",10,.5,["DRUM","BASS"],0)
    assert tr["transition_type"] in {"WHITE_FLASH","ZOOM_THROUGH"} and tr["boundary_treatment"] and transition_filter(tr)
    capped=plan_transition("BUILD_ACCELERATE","DROP_RESET",10,.5,[],8); assert capped["transition_type"]=="HARD_CUT"
