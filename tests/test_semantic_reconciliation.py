from src.editorial.reconciliation import group_temporal_actions,reconcile_courier_events,classify_context

def test_overlapping_lane_split_moments_merge():
    ms=[{"moment_id":"a","source_file":"x","source_start":0,"source_end":2,"semantic_action_v2_2":{"label":"LANE_SPLIT_LIKE"}},{"moment_id":"b","source_file":"x","source_start":2.5,"source_end":4,"semantic_action_v2_2":{"label":"LANE_SPLIT_LIKE"}}]
    assert len(group_temporal_actions(ms))==1

def test_separate_action_events_stay_separate():
    ms=[{"moment_id":"a","source_file":"x","source_start":0,"source_end":1,"semantic_action_v2_2":{"label":"OVERTAKE_LIKE"}},{"moment_id":"b","source_file":"x","source_start":10,"source_end":11,"semantic_action_v2_2":{"label":"OVERTAKE_LIKE"}}]
    assert len(group_temporal_actions(ms))==2

def test_old_pickup_and_handoff_reconcile():
    es=[{"event_id":"1","state":"PICKUP_INTERACTION","global_start":1,"global_end":2,"source_file":"x","source_start":1,"source_end":2},{"event_id":"2","state":"HANDOFF_INTERACTION","global_start":3,"global_end":4,"source_file":"x","source_start":3,"source_end":4}]
    assert [x["type"] for x in reconcile_courier_events(es)]==["ORDER_ACQUIRED","HANDOFF"]

def test_routine_context_is_low_motion_human():
    assert classify_context({"action_score":.05,"human_score":.5})=="ROUTINE_WALK"
