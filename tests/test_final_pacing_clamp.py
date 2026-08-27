from src.final_pacing_clamp import choose_refresh, clamp_timeline, refresh_deadline, shot_metrics


def phrase():return [{"phrase_id":"p","start":0,"end":10,"edit_role":"GROOVE_STEADY","motif":"TWO_TWO"}]


def test_over_five_second_shot_rejected():
    timeline,_=clamp_timeline([],phrase(),[],10);assert shot_metrics(timeline,10)["shots_over_5"]==0


def test_cyclic_groove_gets_refresh_deadline():assert refresh_deadline("GROOVE_STEADY",True)<=3.6


def test_strong_anchor_preferred_over_pacing_refresh():
    c={"time":3.2,"candidate_id":"c","support_family_count":2,"support_families":["DRUM","METER"],"attention_score":.8,"local_novelty":{},"raw_evidence":[{"type":"DOWNBEAT"}]}
    assert choose_refresh(3,0,6,[c])["primary_reason"]=="MULTISTEM_DOWNBEAT_CONVERGENCE"


def test_pacing_refresh_is_honest():
    x=choose_refresh(3,0,6,[]);assert x["primary_reason"]=="PACING_REFRESH" and not x["music_anchored"] and not x["support_families"]


def test_no_microshot_created():
    timeline,_=clamp_timeline([],phrase(),[],10);assert shot_metrics(timeline,10)["microshots_under_0_75"]==0
