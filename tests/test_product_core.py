import json
from src.editorial.storybeat import StoryBeatEngine, exact_subwindows, compare_cycle_plans
from src.editorial.boundary import boundary_salience
from src.editorial.migration import migrate_dataset_v2_2

def test_routine_suppressed_and_consequence_kept():
    e=StoryBeatEngine(); beats=e.detect([{"type":"ROUTINE_WALK","start":0,"end":20},{"type":"ORDER_ACQUIRED","start":20,"end":22,"consequence":True}])
    out=e.suppress_routine(beats); assert [x.type for x in out]==["ORDER_ACQUIRED"]

def test_exact_windows_are_top_k_not_single_center():
    rows=exact_subwindows({"moment_id":"m","start":0,"end":4,"action_apex_time":3,"framing_score":1},1,step=.5,top_k=5)
    assert len(rows)==5 and rows[0].start>=2

def test_no_temporal_cluster_propagation():
    out=migrate_dataset_v2_2({"deep_semantics":{"labels":["ROAD","OVERTAKE"]},"semantic_action_v2_2":{"label":"HANDOFF"}})
    assert "OVERTAKE" not in out["environment_labels"] and not out.get("semantic_action_v2_2")

def test_boundary_uses_actual_evidence():
    assert boundary_salience({"luma":0,"state":"A"},{"luma":1,"state":"B"})["score"]>0

def test_multi_cycle_not_penalized_by_count():
    from src.core.models import StoryBeat, DeliveryCycle
    plans=compare_cycle_plans([StoryBeat(beat_id="b",type="ORDER_DELIVERED",cycle_id="c1",importance=1),StoryBeat(beat_id="b2",type="HANDOFF",cycle_id="c2",importance=1)],[DeliveryCycle(cycle_id="c1",completeness=1),DeliveryCycle(cycle_id="c2",completeness=1)])
    assert any(p.cycle_count==2 for p in plans)
