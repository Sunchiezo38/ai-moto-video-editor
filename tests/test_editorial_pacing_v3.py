import numpy as np

from src.editorial_pacing_v3 import (build_hierarchy, infer_metrical_grid, optimize_cuts,
    pacing_pass, pathological_fixture_validation, plan_transitions, shot_statistics)


def candidate(t,level=2,reason="VOCAL_PHRASE_END",salience=.8):
    return {"time":t,"level":level,"primary_reason":reason,"salience":salience,"event_id":str(t),"evidence":[],"secondary_reasons":[]}


def test_metrical_grid_infers_observed_gap_120_bpm():
    observed=[i*.5 for i in range(20) if i not in {5,6,7}]
    grid=infer_metrical_grid(observed,10,120)
    assert 20<=len(grid["beats"])<=21 and grid["inferred_beats"]>=3


def test_metrical_grid_136_bpm_and_phase_alignment():
    period=60/136; observed=[.12+i*period for i in range(30)]
    grid=infer_metrical_grid(observed,13,136)
    assert grid["median_error_ms"]<1 and abs(grid["phase"]-.12)<.01


def test_half_double_candidates_keep_requested_level():
    assert infer_metrical_grid([0,.5,1],2,120)["period"]==.5
    assert infer_metrical_grid([0,.25,.5],1,240)["period"]==.25


def test_dense_anchors_reduced_by_refractory_and_target_band():
    items=[candidate(i*.25,1,"IMPACT") for i in range(1,450)]
    decisions=optimize_cuts(items,113.737,"dynamic",[],[])
    assert len(decisions)<70
    assert min(np.diff([x["cut_time"] for x in decisions]))>=.99


def test_beat_and_snare_alone_are_not_high_level_cut_events():
    graph=[{"event_id":"x","time":1,"salience":.8,"evidence":[{"type":"SNARE_LIKE","source":"drums","time":1,"strength":.8}]}]
    hierarchy=build_hierarchy(graph,[],[],[],{"beats":[]})
    assert hierarchy[0]["level"]==0


def test_section_phrase_and_fill_priorities():
    graph=[{"event_id":"a","time":1,"salience":.8,"evidence":[{"type":"VOCAL_PHRASE_END"}]},
           {"event_id":"b","time":3,"salience":.8,"evidence":[{"type":"DRUM_FILL_END"}]}]
    h=build_hierarchy(graph,[],[],[{"section_id":"s","start":5}],{"beats":[]})
    assert [x["level"] for x in h]==[2,2,3]


def test_transition_is_not_source_shot():
    d=[{"cut_time":0,"primary_reason":"SECTION_BOUNDARY"},{"cut_time":2,"primary_reason":"DROP"}]
    transition=plan_transitions(d)[0]
    assert transition["duration_frames"]==2 and transition["source_shot_duration"]==0


def test_pathological_v08_fixture_fails():
    result=pathological_fixture_validation()
    assert result["actual"]=="FAIL" and not result["validation_passed"]


def test_dynamic_validation_rejects_short_median():
    ok,reasons=pacing_pass("dynamic",{"cuts_per_minute":28,"shot_median":.83,"percent_under_0_75":20,"percent_under_0_5":5,"max_consecutive_microshots":3})
    assert not ok and reasons
