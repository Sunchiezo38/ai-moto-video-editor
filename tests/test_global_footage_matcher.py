from collections import Counter
from pathlib import Path
import json

from src.global_footage_matcher import allowed, component_score, diagnose, freeze_timeline, match, qa, source_window

CFG=json.loads(Path("config/global_footage_matcher_v1.json").read_text())

def moment(i,tier="USABLE",family="SCENIC",start=0,end=8,cluster=None,source=None):
    return {"moment_id":f"m{i}","source_file":source or f"s{i}.mp4","source_start":start,"source_end":end,"semantic_event_start":start,"semantic_event_end":end,"semantic_event_apex":(start+end)/2,"subwindow_hints_v2":[{"duration":2,"start":2,"end":4,"score":.8}],"tier_v2_2":tier,"framing_v2":{"framing_quality_v2":.8},"technical_quality":.8,"interestingness_v2_2":.8,"action_score":.7,"action_shape":"SUSTAINED","novelty":.8,"rarity":.5,"label_confidence":.8,"semantic_action_v2_2":{"label":"OVERTAKE" if family=="ROAD_ACTION" else "NO_CLEAR_ACTION"},"deep_semantics":{"primary_label":family},"duplicate_cluster_v2_2":cluster or f"c{i}","semantic_bad_angle_score_v2":.1,"camera_adjustment_confidence_v2":.1}

def timeline(n=2,hero=False):
    shots=[]
    for i in range(n):shots.append({"shot_id":f"s{i}","start":i*2,"end":i*2+2,"duration":2,"phrase_role":"DROP_RESET" if hero and i==0 else "GROOVE","requirement_tier":"HERO_REQUIRED" if hero and i==0 else "GOOD_USABLE_ALLOWED","visual_intent":{"action_level":"HERO" if hero and i==0 else "MEDIUM","motion_shape":"SUSTAINED","content_family":"ANY_GOOD_VISUAL"}})
    return {"shots":shots,"duration":n*2,"rhythm_contract_sha256":"same"}

def test_exact_duration_and_apex_alignment():
    w=source_window(moment(1),3.25);assert w["duration"]==3.25 and w["end"]-w["start"]==3.25
    assert 0<=component_score(moment(1),timeline()["shots"][0],w)["apex_alignment"]<=1

def test_usable_allowed_but_rejected_never_selected():
    shot=timeline(1)["shots"][0];assert allowed(moment(1),shot,CFG)[0];assert not allowed(moment(2,"REJECTED"),shot,CFG)[0]
    result=match(timeline(1),[moment(1),moment(2,"REJECTED")],CFG,"QUALITY_FIRST");assert result["assignments"][0]["moment_id"]=="m1"

def test_hero_required_only_structural_and_reserved():
    actions=[{"time":2,"action":"CUT","motif":"PREDROP","primary_reason":"PACING_PLANNED","phrase_id":"p","transition":"HARD_CUT"},{"time":4,"action":"CUT","motif":"DROP","primary_reason":"STRUCTURAL","phrase_id":"p","transition":"HARD_CUT"}]
    frozen=freeze_timeline(actions,6);assert frozen["shots"][0]["requirement_tier"]!="HERO_REQUIRED";assert frozen["shots"][1]["requirement_tier"]=="HERO_REQUIRED"
    result=match(timeline(2,True),[moment(1,"HERO"),moment(2,"STRONG"),moment(3,"USABLE")],CFG,"ACTION_BALANCED");assert result["assignments"][0]["moment_tier"] in {"HERO","STRONG"}

def test_diagnostic_is_deterministic_and_usable_improves_fill():
    t=timeline(2);ms=[moment(1,"USABLE","SCENIC"),moment(2,"USABLE","ROAD_ACTION")];a=diagnose(t,ms,CFG);b=diagnose(t,ms,CFG);assert a==b and a["slots_fillable_if_usable_allowed"]>0

def test_global_optimizer_tracks_diversity_and_beats_greedy_reuse_fixture():
    t=timeline(3);ms=[moment(1,"STRONG",cluster="same",source="same.mp4"),moment(2,"USABLE"),moment(3,"USABLE")];r=match(t,ms,CFG,"ACTION_BALANCED");q=qa(r);assert q["unique_moments"]>=2 and q["max_moment_reuse"]<3

def test_near_duplicate_semantic_and_source_penalties_are_effective():
    t=timeline(2);ms=[moment(1,"STRONG",cluster="x",source="a.mp4"),moment(2,"STRONG",cluster="x",source="a.mp4"),moment(3,"USABLE",cluster="z",source="b.mp4")];q=qa(match(t,ms,CFG,"CINEMATIC_DIVERSE"));assert q["near_duplicate_adjacent_count"]==0 and q["same_source_adjacent_rate"]==0

def test_same_music_cuts_and_style_determinism():
    t=timeline(3);ms=[moment(i,"STRONG",family="ROAD_ACTION" if i%2 else "SCENIC") for i in range(1,8)];a=match(t,ms,CFG,"QUALITY_FIRST");b=match(t,ms,CFG,"QUALITY_FIRST");c=match(t,ms,CFG,"ACTION_BALANCED");assert a==b and a["timeline_hash"]==c["timeline_hash"]

def test_yield_degrades_with_cross_video_reuse():
    t=timeline(1);ms=[moment(1,"STRONG")];a=match(t,ms,CFG,"ACTION_BALANCED");b=match(t,ms,CFG,"ACTION_BALANCED",Counter({"m1":3}));assert b["assignments"][0]["match_score"]<a["assignments"][0]["match_score"]

def test_real_artifacts_preserve_frozen_duration_and_music_only():
    p=Path("Result/timelines/frozen_music_timeline_for_matcher_v1.json")
    if not p.exists():return
    frozen=json.loads(p.read_text());man=json.loads(Path("Result/timelines/assignment_action_balanced_v1.json").read_text());assert man["timeline_hash"]==frozen["rhythm_contract_sha256"] and man["audio_mode"]=="music_only" and man["duration"]==frozen["duration"]

def test_dataset_and_raw_are_inputs_not_outputs():
    source=Path("src/global_footage_matcher.py").read_text();assert "write_json(root/\"Result/dataset" not in source and "Florence" not in source
