from src.candidates import from_transcript
from src.dedup import temporal_deduplicate
from src.models import Candidate, MediaFile
from src.speech import TranscriptSegment
from src.speech_semantics import analyze


def media():
    return MediaFile("a.mp4", "a.mp4", 1, 1, 100, 1920, 1080, 30, "h264", "aac")


def test_speech_only_candidate_survives_low_motion():
    transcript = TranscriptSegment("t", "a.mp4", 10, 20, "Заказ готов, спасибо", "ru", confidence=.8)
    candidate = from_transcript(media(), transcript, analyze(transcript))
    assert candidate.score >= 35
    assert candidate.speech_regions


def test_overlap_dedup_keeps_strong_and_merges_reasons():
    weak = Candidate("a", "a", 1, 10, 40, ["motion"])
    strong = Candidate("a", "a", 2, 9, 80, ["speech"])
    kept, suppressed = temporal_deduplicate([weak, strong])
    assert len(kept) == len(suppressed) == 1
    assert kept[0].score == 80
    assert {"motion", "speech"}.issubset(kept[0].reasons)
