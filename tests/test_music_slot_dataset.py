from __future__ import annotations

import pytest

from src.dataset_engine import exact_window
from src.effects import plan_effects
from src.music_engine import TAXONOMY, _section
from src.slot_matcher import match_slots


def moment(mid="m1", source="a.mp4", action=.8, tags=None):
    return {"moment_id": mid, "source": source, "candidate_start": 10., "candidate_end": 20., "candidate_duration": 10.,
            "tags": tags or ["ROAD_ACTION"], "scores": {"interest": .8, "action": action, "motion": .8,
            "novelty": .7, "visual_quality": .9, "framing_quality": .9},
            "motion": {"apex_time": 15.}, "technical": {"camera_adjustment_probability": 0., "blur_fraction": .1, "occlusion_fraction": 0.}}


def slot(sid="slot_1", start=0., duration=2., role="peak"):
    return {"slot_id":sid,"timeline_start":start,"timeline_end":start+duration,"duration":duration,
            "music":{"anchor_salience":.9,"impact_offset":1.2,"edit_role":role},
            "content_request":{"preferred_types":["ROAD_ACTION"],"motion_target":.8}}


@pytest.mark.parametrize("duration", [.5, .75, 1., 1.765, 3.5, 7., 10.])
def test_exact_window_supports_arbitrary_duration(duration):
    value = exact_window(moment(), duration, duration*.6)
    assert value["source_out"]-value["source_in"] == pytest.approx(duration)
    assert value["source_in"] >= 10 and value["source_out"] <= 20


def test_exact_window_rejects_too_long():
    assert exact_window(moment(), 10.1) is None


def test_apex_alignment():
    value=exact_window(moment(),2.,1.2)
    assert value["action_apex"]-value["source_in"] == pytest.approx(1.2)


def test_matcher_exact_duration_and_deterministic():
    timeline={"slots":[slot()]}; items=[moment()]
    a=match_slots(timeline,items); b=match_slots(timeline,items)
    assert a==b and a["assignments"][0]["duration"]==2


def test_matcher_applies_reuse_penalty():
    timeline={"slots":[slot("a",0),slot("b",2)]}
    result=match_slots(timeline,[moment("m1","a"),moment("m2","b",.75)])
    assert len({x["moment_id"] for x in result["assignments"]})==2


def test_peak_effect_budget_and_hard_cut_default():
    assignments=[{"slot_id":f"s{i}"} for i in range(20)]
    slots=[slot(f"s{i}",i*2,role="peak" if i%2==0 else "develop") for i in range(20)]
    effects=plan_effects(assignments,slots)
    assert sum(x["cost"] for x in effects)<=1
    assert sum(x["transition_in"]=="hard_cut" for x in effects)>15


def test_taxonomy_contract():
    for item in ["ESTABLISHING","HERO_ACTION","LANE_SPLIT","PICKUP","HANDOFF","BIKE_DETAIL","UNEXPECTED"]:
        assert item in TAXONOMY


def test_section_policy_has_peak_and_contrast():
    assert _section(40,100)[1]=="peak"
    assert _section(55,100)[1]=="contrast"
