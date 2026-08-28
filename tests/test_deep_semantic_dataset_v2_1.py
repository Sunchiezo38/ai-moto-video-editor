import numpy as np
import json, sqlite3
from pathlib import Path

from src.deep_semantic_dataset_v2_1 import jsonable, pack_times, priority_ids
from src.vision_providers import camera_adjustment_v2, corner_score, exact_subwindow_hints, flow_features, lane_split_score, overtake_score

def moment(**kw):
    base={"moment_id":"m1","source_start":0.,"source_end":10.,"action_apex_time":5.,"tier":"USABLE","human_score":0.,"bad_angle_score":0.,"camera_adjustment_probability":0.,"interestingness":.5}
    base.update(kw);return base

def test_pack_is_ordered_bounded_and_multiframe():
    t=pack_times(moment());assert 6<=len(t)<=10 and t==sorted(t) and min(t)>=0 and max(t)<=10 and 5 in t

def test_priority_includes_strong_human_and_rejected():
    rows=[moment(moment_id="s",tier="STRONG"),moment(moment_id="h",human_score=.8),moment(moment_id="r",tier="REJECTED")];assert priority_ids(rows)=={"s","h","r"}

def test_flow_is_real_farneback_and_static_is_low():
    frames=[np.zeros((48,64,3),np.uint8) for _ in range(3)];f=flow_features(frames,2);assert f["provider"]=="opencv_farneback" and f["mean_flow_magnitude"]<.01

def test_corner_requires_normalized_yaw_asymmetry():
    f={"yaw_flow":.05,"left_flow":5.,"right_flow":5.,"motion_coherence":.9,"provider":"opencv_farneback"};assert corner_score(f,.5)["confidence"]==0

def test_overtake_requires_multiple_frames():
    assert overtake_score([[]],{})["confidence"]==0

def test_lane_split_requires_bilateral_support():
    flow={"center_flow":1.,"left_flow":1.,"right_flow":1.};r=lane_split_score([[{"label":"car","area":.1,"center":[.2,.5]}] for _ in range(4)],flow);assert not r["bilateral_support"] and r["confidence"]<.55

def test_adjustment_needs_temporal_episode():
    assert not camera_adjustment_v2([1,1,1],[0,0,0],[.4,.4,.4])["episode"]

def test_subwindows_are_exact_and_apex_inside():
    rows=exact_subwindow_hints(1,9,5,.7);assert rows and all(x["start"]<=5<=x["end"] and abs((x["end"]-x["start"])-x["duration"])<1e-8 for x in rows)

def test_numpy_values_are_jsonable():
    value=jsonable({"x":np.bool_(True),"y":np.float32(.5)});assert value=={"x":True,"y":.5}

def test_generated_v2_1_artifacts_are_complete_when_present():
    path=Path("Result/dataset/moments_v2_1.json")
    if not path.exists():return
    moments=json.loads(path.read_text(encoding="utf8"))["moments"];assert len(moments)==808 and all(x["deep_analysis_status"] for x in moments);assert len(list(Path("Result/dataset/v2_1/contact_sheets").glob("*.jpg")))==808
    db=sqlite3.connect("Result/dataset/moto_dataset_v2_1.sqlite");tables={x[0] for x in db.execute("select name from sqlite_master where type='table'")};assert {"sources","moments","moment_labels","moment_embeddings","temporal_actions","framing_scores","duplicate_clusters","rejections","analysis_versions"}<=tables;assert db.execute("select count(*) from moments").fetchone()[0]==808;db.close()
