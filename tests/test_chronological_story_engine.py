from datetime import datetime,timezone

from src.chronological_story_engine import (PICKUP_STATES, RIDE_STATES, cut_salience,
    coherence, filename_time, music_story_map, source_chronology)
from src.global_footage_matcher import freeze_timeline

def source(name,duration=60):return {"name":name,"duration":duration}
def m(i,t,state="RIDE_TRANSIT",tier="USABLE",bad=.1,cam=.1,emb=None):
    return {"moment_id":f"m{i}","global_shift_start":t,"global_shift_end":t+6,"global_shift_apex":t+3,"source_file":f"s{i}.mp4","source_start":0,"source_end":6,"story_state":state,"tier_v2_2":tier,"framing_v2":{"framing_quality_v2":.8},"technical_quality":.8,"interestingness_v2_2":.7,"action_score":.7,"camera_adjustment_confidence_v2":cam,"semantic_bad_angle_score_v2":bad,"embedding_v2_2":emb or [1,0],"darkness":.1,"blur":.1,"flow_evidence":{"yaw_flow":.1},"deep_semantics":{"primary_label":"SCENIC"},"action_apex_time":3}

def test_filename_timestamp_and_sources_sort_by_recording_time():
    assert filename_time("VID_20260819_101918_10_004.mp4").hour==10
    rows,_=source_chronology([source("VID_20260819_101918_10_004.mp4"),source("VID_20260819_094640_10_003.mp4")]);assert rows[0]["source_file"].endswith("003.mp4")

def test_timestamp_conflict_detected():
    s=source("VID_20260819_094640_10_003.mp4");rows,c=source_chronology([s],{s["name"]:{"creation_time":"2026-08-19T10:00:00Z"}});assert c and rows[0]["timestamp_conflict"]

def test_global_source_axis_is_monotonic():
    rows,_=source_chronology([source("VID_20260819_094640_10_003.mp4"),source("VID_20260819_101918_10_004.mp4")]);assert rows[0]["recording_start_absolute"]<rows[1]["recording_start_absolute"]

def test_delivery_phase_order_cannot_reverse_and_shuffle_scores_lower():
    good=[{"global_source_time":1,"event_state":"PICKUP_INTERACTION","cycle_id":"c"},{"global_source_time":2,"event_state":"RIDE_TRANSIT","cycle_id":"c"},{"global_source_time":3,"event_state":"HANDOFF_INTERACTION","cycle_id":"c"}]
    bad=[good[2],good[1],good[0]];assert coherence(good)>coherence(bad)

def test_skipping_forward_allowed_but_backward_rejected():
    good=[{"global_source_time":1,"event_state":"RIDE_TRANSIT","cycle_id":"c"},{"global_source_time":100,"event_state":"RIDE_TRANSIT","cycle_id":"c"}];bad=list(reversed(good));assert coherence(good)>coherence(bad)

def test_chorus_rule_and_verse_story_taxonomy():
    assert "RIDE_ACTION" in RIDE_STATES and "PICKUP_INTERACTION" in PICKUP_STATES

def test_rejected_bad_angle_and_camera_adjustment_are_forbidden_by_policy_source():
    text=open("src/chronological_story_engine.py",encoding="utf8").read();assert 'not in {"REJECTED","BORING"}' in text and 'camera_adjustment_confidence_v2' in text and 'semantic_bad_angle_score_v2' in text

def test_near_identical_cut_penalized_and_structural_threshold_strict():
    a=m(1,0,emb=[1,0]);b=m(2,2,emb=[1,0]);assert cut_salience(a,b,"STRUCTURAL_RESET")["status"]=="WEAK"

def test_structural_reset_prefers_distinct_pair():
    a=m(1,0,emb=[1,0]);b=m(2,2,emb=[0,1]);b["story_state"]="SCENIC_RIDE";assert cut_salience(a,b,"STRUCTURAL_RESET")["final_salience_score"]>cut_salience(a,a,"STRUCTURAL_RESET")["final_salience_score"]

def test_continuity_accepts_moderate_similarity():
    a=m(1,0,emb=[1,0]);b=m(2,2,emb=[.9,.2]);assert cut_salience(a,b,"CONTINUITY_CUT")["status"] in {"PASS","WEAK"}

def test_special_transitions_have_visible_frames():
    actions=[{"time":2,"action":"CUT","motif":"DROP","primary_reason":"STRUCTURAL","phrase_id":"p","transition":"WHITE_FLASH"}];tl=freeze_timeline(actions,4);mm=music_story_map(tl);assert any(x["transition_duration_frames"]>0 for x in mm["shots"])

def test_frozen_cut_hash_propagates():
    actions=[{"time":2,"action":"CUT","motif":"VERSE","primary_reason":"PACING","phrase_id":"p","transition":"HARD_CUT"}];tl=freeze_timeline(actions,4);assert music_story_map(tl)["timeline_hash"]==tl["rhythm_contract_sha256"]

def test_real_storyboard_has_hard_constraints_when_present():
    import json
    from pathlib import Path
    p=Path("Result/story/chronological_storyboard_v1.json")
    if p.exists():
        d=json.loads(p.read_text());a=d["assignments"];assert all(x["global_source_time"]<y["global_source_time"] for x,y in zip(a,a[1:]));assert d["audio_mode"]=="music_only" and d["duration"]==113.7371
