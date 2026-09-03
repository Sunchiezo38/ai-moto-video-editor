from tools.package_shorts_review_v1 import novelty, weakness


def test_weak_shot_diagnostic_flags_low_signal_crop():
    shot={"crop_confidence":.2,"semantic_clarity":.2,"dino_recent_novelty":.01,"dino_story_novelty":.01,"dino_global_novelty":.01,"near_duplicate_penalty":.1}
    flag,reasons=weakness(shot,.01,.01)
    assert flag=="PROBABLE_REPLACE" and reasons


def test_dino_novelty_is_deterministic_mean_of_runtime_terms():
    assert novelty({"dino_recent_novelty":.3,"dino_story_novelty":.6,"dino_global_novelty":.9})==.6
