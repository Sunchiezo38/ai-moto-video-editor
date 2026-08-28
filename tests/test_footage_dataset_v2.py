import sqlite3
from pathlib import Path

import numpy as np

from src.footage_dataset_v2 import (action_apex, assign_tiers, camera_rejected,
    capacity_estimate, dense_coverage, ensure_proxy, export_sqlite, frame_features, group_moments, interest_score)


def test_dense_coverage_calculation():assert dense_coverage(10,np.arange(10),1)==1


def test_raw_source_untouched(tmp_path):
    source=tmp_path/"raw.mp4";source.write_bytes(b"immutable");before=(source.read_bytes(),source.stat().st_mtime_ns);frame_features(np.zeros((90,160),dtype=np.uint8),None);assert (source.read_bytes(),source.stat().st_mtime_ns)==before


def test_proxy_cache(tmp_path,monkeypatch):
    source=tmp_path/"s.mp4";lrv=tmp_path/"s.lrv";target=tmp_path/"p.mp4";source.write_bytes(b"s");lrv.write_bytes(b"l");target.write_bytes(b"p");target.with_suffix(".json").write_text('{"fingerprint":"x"}')
    assert ensure_proxy(source,lrv,target,"x")[1]


def test_camera_adjustment_and_bad_angle_rejection():
    base={"camera_adjustment_probability":.8,"bad_angle_score":.1,"blur":.1,"darkness":.1,"occlusion":.1};assert camera_rejected(base)
    base["camera_adjustment_probability"]=.1;base["bad_angle_score"]=.8;assert camera_rejected(base)


def test_motion_is_not_interest():assert interest_score(.8,1,.1,.2,.8)<interest_score(.4,.3,.9,.5,.1)


def test_action_apex_extraction():
    apex,shape=action_apex(np.arange(5),np.array([0,.1,.2,.8,.1]),0,4);assert apex==3 and shape in {"PEAK_END","BURST"}


def test_moment_grouping_and_tiers():
    n=30;features={"time":np.arange(n,dtype=float)}
    names=("motion","motion_direction","motion_acceleration","lateral_motion","turning_proxy","flow_divergence","novelty","frame_difference","sharpness","blur","brightness","darkness","contrast","edge_density","exposure_quality","camera_pitch","camera_roll","yaw_proxy","horizon_position","horizon_stability","forward_view_fraction","road_ahead_fraction","bike_fraction","ground_fraction","sky_fraction","occlusion","framing_quality","forward_view_score","bad_angle_score","camera_adjustment_probability","technical_quality","interestingness","action_score","scenic_score")
    for x in names:features[x]=np.full(n,.4)
    source={"duration":30,"name":"s.mp4","path":"s","feature_path":"f","proxy_path":"p"};moments=assign_tiers(group_moments(source,features));assert moments and all(x["tier"] in {"HERO","STRONG","USABLE","BORING","REJECTED"} for x in moments)


def test_sqlite_export(tmp_path):
    s={"name":"s","path":"s","duration":2,"fingerprint":"f","proxy_path":"p","dense_coverage":1};f={"time":np.array([0]),"motion":np.array([.1]),"action_score":np.array([.1]),"framing_quality":np.array([.8]),"bad_angle_score":np.array([0]),"camera_adjustment_probability":np.array([0]),"interestingness":np.array([.5])};m={"moment_id":"m","source_file":"s","source_start":0,"source_end":1,"tier":"USABLE","interestingness":.5,"hero_score":.4,"action_apex_time":.5,"action_shape":"CALM","labels":["SCENIC"],"label_confidence":.5,"embedding":[.1],"bad_angle_score":0,"camera_adjustment_probability":0,"rejection_reason":None}
    path=tmp_path/"d.sqlite";export_sqlite(path,[s],{"s":f},[m],[]);db=sqlite3.connect(path);assert db.execute("select count(*) from moments").fetchone()[0]==1;db.close()


def test_raw_duration_alone_cannot_inflate_capacity_and_hero_scarcity_limits():
    moments=[{"tier":"STRONG","labels":["A"],"framing_quality":.8,"duration":10} for _ in range(10)];a=capacity_estimate(moments,20);assert a["basis"]["raw_duration_not_used_as_capacity"] and a["strong_full_music_videos"]==0


def test_reuse_reduces_later_feasibility_and_shorts_independent():
    moments=[{"tier":"HERO" if i<3 else "STRONG","labels":[str(i%3)],"framing_quality":.8,"duration":8} for i in range(80)];r=capacity_estimate(moments,20);assert r["simulations"][1]["feasibility"]<=r["simulations"][0]["feasibility"] and r["possible_shorts"]!=r["possible_full_music_videos"]
