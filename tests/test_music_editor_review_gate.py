import subprocess

from src.music_editor_review_gate import (CUT_COLUMNS, TRANSITION_COLUMNS, chunk_ranges,
    cut_qa, motif_qa, probe_media, shot_duration_qa, suspicious_ranking, transition_qa)


PHRASES=[{"phrase_id":"p1","start":0,"end":5,"edit_role":"VOCAL_HOLD","motif":"LONG_HOLD","drum_density":1,"energy":.3},
         {"phrase_id":"p2","start":5,"end":10,"edit_role":"DROP_RESET","motif":"DROP_RESET","drum_density":3,"energy":.9}]


def test_cut_qa_schema():
    cuts=[{"time":5,"phrase_id":"p2","motif":"DROP_RESET","primary_reason":"DROP_SECTION_RESET","support_families":["DRUM","STRUCTURE"],"music_anchored":True,"score":.9,"transition":"WHITE_FLASH"}]
    rows=cut_qa(cuts,PHRASES,[],[],[5],[5]); assert list(rows[0])==CUT_COLUMNS and rows[0]["qa_flag"]=="OK"


def test_transition_qa_schema():
    tr=[{"cut_time":5,"peak_time":5,"transition_type":"WHITE_FLASH","from_role":"VOCAL_HOLD","to_role":"DROP_RESET","reason":"ROLE","support_families":[],"energy_delta":.6}]
    rows=transition_qa(tr,PHRASES); assert list(rows[0])==TRANSITION_COLUMNS and rows[0]["frame_error"]==0


def test_shot_duration_flags():
    shots=[{"duration":5,"phrase_role":"PEAK_DRIVE","cut_out_reason":"DOWNBEAT","shot_id":"s"},{"duration":.7,"phrase_role":"PEAK_DRIVE","cut_out_reason":"DROP","shot_id":"x"}]
    report=shot_duration_qa(shots); assert report["shots_under_1s"]==1 and len(report["flagged_over_4s"])==1


def test_motif_repetition_flags_three_consecutive():
    p=[{"phrase_id":f"p{i}","motif":"TWO_TWO","edit_role":"GROOVE_STEADY"} for i in range(3)]
    assert motif_qa(p)["flagged"]==1


def test_suspicious_ranking_is_deterministic():
    rows=[{"time":2,"qa_flag":"WEAK_SUPPORT","confidence":.2,"phrase_id":"p","support_families":""}]
    shots=[{"end":2,"duration":5}]; assert suspicious_ranking(rows,shots,{})==suspicious_ranking(rows,shots,{})


def test_chunks_cover_track_overlap_and_stay_in_bounds():
    chunks=chunk_ranges(46); assert chunks[0][0]==0 and chunks[-1][1]==46
    assert all(0<=a<b<=46 and b-a<=15 for a,b in chunks)
    assert all(a2<b1 for (a1,b1),(a2,b2) in zip(chunks,chunks[1:]))


def test_review_media_duration_resolution_and_audio(tmp_path):
    target=tmp_path/"review.mp4"
    subprocess.run(["ffmpeg","-y","-f","lavfi","-i","color=black:s=1920x1080:r=30:d=0.5","-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=0.5","-c:v","libx264","-threads","2","-preset","ultrafast","-pix_fmt","yuv420p","-c:a","aac","-shortest",str(target)],check=True,capture_output=True)
    info=probe_media(target); assert abs(info["duration"]-.5)<.05
    assert (info["width"],info["height"],info["fps"],info["audio_present"])==(1920,1080,"30/1",True)
