import numpy as np,pytest
from src.shorts.dino_editor import ShortCandidate,ShortFormMatcher,tracked_crop,validate_dino_config
def c(i,e):return ShortCandidate(i,i,"x",0,2,.5,.5,.5,.5,e)
def test_dino_novelty_changes_score():
    m=ShortFormMatcher();x=c("x",[1,0]);assert m.score(x,[np.array([0.,1.])],True)!=m.score(x,[np.array([0.,1.])],False)
def test_near_duplicate_penalized():
    m=ShortFormMatcher();x=c("x",[1,0]);m.score(x,[np.array([1.,0.])]);assert x.duplicate_penalty>0
def test_visually_diverse_replacement_wins():
    m=ShortFormMatcher();a=c("a",[1,0]);b=c("b",[0,1]);assert m.choose([a,b],[np.array([1.,0.])]).candidate_id=="b"
def test_unused_dino_config_fails():
    with pytest.raises(ValueError):validate_dino_config({"unused":1})
def test_tracked_crop_is_not_center_for_eligible_shot():assert tracked_crop(.75,.9)[0]!=656
def test_low_confidence_crop_falls_back_center():assert tracked_crop(.75,.1)[0]==656
