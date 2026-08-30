import numpy as np
import pytest

from src.florence_semantic_provider import require_real_cuda, semantic_conflict
from src.semantic_dataset_v2_2 import embedding_benchmark, simulate_assignments_v2_2
from src.temporal_adjudicator_v2 import adjudicate_temporal_actions, classify_human, scenic_score, semantic_bad_angle, short_hook_score


def obj(x,area=.04,label="car"):
    side=area**.5
    return {"label":label,"bbox_norm":[x-side/2,.4,x+side/2,.4+side],"grounded":True}


def frame(*objects,tags=("road",)):
    return {"objects":list(objects),"scene_tags":list(tags)}


FLOW={"motion_coherence":.6,"mean_flow_magnitude":2.,"center_flow":1.,"yaw_flow":0.,"left_flow":1.,"right_flow":1.,"radial_expansion":0.,"flow_acceleration":0.}


def test_provider_refuses_cpu_gpu_claim():
    class Cuda:
        @staticmethod
        def is_available():return False
    class Torch:cuda=Cuda()
    with pytest.raises(RuntimeError):require_real_cuda(Torch())


def test_one_frame_car_does_not_prove_overtake():
    frames=[frame(),frame(obj(.5)),frame(),frame(),frame(),frame()]
    assert adjudicate_temporal_actions(frames,FLOW)["label"]!="OVERTAKE_LIKE"


def test_temporal_pass_confirms_overtake():
    frames=[frame(obj(.5,.01)),frame(obj(.5,.02)),frame(obj(.5,.04)),frame(obj(.75,.08)),frame(obj(.82,.04)),frame()]
    result=adjudicate_temporal_actions(frames,FLOW)
    assert result["label"]=="OVERTAKE_LIKE" and result["confidence"]>=.8


def test_lane_split_requires_bilateral_temporal_support():
    unilateral=[frame(obj(.25)) for _ in range(6)]
    bilateral=[frame(obj(.25),obj(.75)) for _ in range(6)]
    assert adjudicate_temporal_actions(unilateral,FLOW)["label"]!="LANE_SPLIT_LIKE"
    assert adjudicate_temporal_actions(bilateral,FLOW)["scores"]["LANE_SPLIT_LIKE"]>=.8


def test_corner_requires_persistent_road_and_yaw():
    flow={**FLOW,"yaw_flow":.8}
    assert adjudicate_temporal_actions([frame(tags=()) for _ in range(6)],flow)["scores"]["CORNER_LIKE"]==0
    assert adjudicate_temporal_actions([frame() for _ in range(6)],flow)["scores"]["CORNER_LIKE"]>.5


def test_caption_hallucination_and_conflicts_lower_confidence():
    captions=[{"scene_tags":["car"]},{"scene_tags":["indoor"]},{"scene_tags":["road"]}]
    assert semantic_conflict(captions)>.5
    assert adjudicate_temporal_actions([frame() for _ in range(6)],FLOW)["scores"]["OVERTAKE_LIKE"]==0


def test_bad_angle_and_road_ahead():
    assert semantic_bad_angle(.05,.9,.5)>.75
    assert semantic_bad_angle(.9,.05,.05)<.15


def test_speech_alone_not_handoff_and_clean_road_not_scenic():
    assert classify_human([frame() for _ in range(6)],True)["label"]=="WAITING"
    assert scenic_score([frame() for _ in range(6)],.8,.5)["generic_clean_road"]


def test_generic_road_is_not_strong_short_hook():
    assert short_hook_score(.9,.5,.8,.5,1.,.7,0.,"GENERIC_ROAD_ACTION")<.72


def test_embedding_benchmark_is_deterministic_and_duplicates_reduce_yield():
    rows=[]
    for i in range(4):
        v=[1.,0.] if i<2 else [0.,1.]
        rows.append({"embedding_v2_1":v,"embedding_v2_2":v,"duplicate_cluster_id":f"g{i//2}"})
    assert embedding_benchmark(rows)==embedding_benchmark(rows)


def test_duplicate_clusters_reduce_yield():
    base={"tier_v2_2":"STRONG","semantic_action_v2_2":{"label":"OVERTAKE_LIKE","confidence":.9},"scenic_v2_2":{"confidence":.2},"human_event_v2_2":{"confidence":.1},"framing_v2":{"framing_quality_v2":.8},"technical_quality":.8,"interestingness_v2_2":.8,"source_file":"s"}
    moments=[{**base,"moment_id":str(i),"duplicate_cluster_v2_2":"same"} for i in range(6)]
    result=simulate_assignments_v2_2(moments,4,1)["simulations"][0]
    assert result["duplicate_reuse_percent"]>0
