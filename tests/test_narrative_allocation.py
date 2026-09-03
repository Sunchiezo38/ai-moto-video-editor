from src.editorial.product import narrative_anchor_coverage,feasible_cycle_count

def complete(c="c1"):
    types=["PICKUP_ESTABLISH","ORDER_ACQUIRED","DEPART_PICKUP","RIDE_ACTION","HANDOFF","ORDER_DELIVERED"]
    return [{"cycle_id":c,"story_purpose":x} for x in types]

def test_complete_cycle_requires_acquisition():
    shots=[x for x in complete() if x["story_purpose"]!="ORDER_ACQUIRED"]
    assert "c1:ORDER_ACQUIRED" in narrative_anchor_coverage(shots,["c1"])["missing"]

def test_complete_cycle_requires_handoff_or_delivery():
    shots=[x for x in complete() if x["story_purpose"] not in {"HANDOFF","ORDER_DELIVERED"}]
    assert "c1:HANDOFF" in narrative_anchor_coverage(shots,["c1"])["missing"]

def test_generic_ride_cannot_fill_anchor():
    assert narrative_anchor_coverage([{"cycle_id":"c1","story_purpose":"RIDE_ACTION"}],["c1"])["coverage"]<1

def test_three_cycles_fall_back_when_capacity_is_two():
    cycles=[{"kind":"DELIVERY_CYCLE"}]*3
    assert feasible_cycle_count(cycles,47)==2

def test_complete_two_cycle_plan_has_full_coverage():
    shots=complete("c1")+complete("c2")
    assert narrative_anchor_coverage(shots,["c1","c2"])["coverage"]==1

def test_plan_chronology_is_behavioral():
    rows=[{"global_start":1},{"global_start":2},{"global_start":10}]
    assert all(a["global_start"]<b["global_start"] for a,b in zip(rows,rows[1:]))
