import numpy as np
from pathlib import Path
from src.vision.dino_backbone import DinoFrameFeatures,DinoPatchMap,patch_correspondence,VisualMemoryIndex
from src.vision.vertical_crop import DinoCropTracker
from src.editorial.ultra_story import StoryClaim,DeterministicNarrativeReasoner,UltraStoryDirector,value_per_second

def feat(tokens):return DinoFrameFeatures("f",0,"dinov2_vits14_reg",28,(2,2),np.ones(3),np.mean(tokens,axis=0),np.array(tokens),"p")
def test_patch_map_spatial_shape():assert DinoPatchMap(feat(np.ones((4,3)))).grid.shape==(2,2,3)
def test_correspondence_persists():assert len(patch_correspondence(DinoPatchMap(feat(np.eye(4,3))),DinoPatchMap(feat(np.eye(4,3)))))==4
def test_visual_retrieval():
    i=VisualMemoryIndex();i.add("a",[1,0]);i.add("b",[0,1]);assert i.query([1,0],1)[0][0]=="a"
def test_cache_roundtrip(tmp_path):
    f=feat(np.ones((4,3)));p=tmp_path/"f.npz";f.save(p);g=DinoFrameFeatures.load(p);assert np.array_equal(f.patch_tokens,g.patch_tokens)
def test_claim_requires_evidence():
    import pytest
    with pytest.raises(ValueError):StoryClaim("fake",[],1).validate()
def test_director_generates_multiple_grounded_plans():
    selected,plans=UltraStoryDirector().direct([{"summary":"pickup","evidence_ids":["b1"],"confidence":.8}],16);assert len(plans)==16 and selected.hook.evidence_ids
def test_compression_preserves_payoff():
    d=UltraStoryDirector();b,_=d.direct([{"summary":"delivery","evidence_ids":["b1"]}],16);assert all(x.payoff for x in d.compress(b))
def test_value_per_second_rises_without_routine():assert value_per_second(4,4,4,4,10)>value_per_second(4,4,4,4,20)
def test_crop_survives_detector_miss():
    t=DinoCropTracker();a=t.update((.2,.2,.4,.6));b=t.update(None,(.21,.2,.41,.6));assert abs(a.center_x-b.center_x)<.1
