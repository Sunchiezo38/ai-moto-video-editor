from src.speech import TranscriptSegment, expand_range, merge_speech_ranges, repetition_ratio, validate_segment, validate_transcript
from src.speech_semantics import DisabledEmbeddingProvider, analyze


def segment(text="Заказ номер двадцать готов", confidence=0.8):
    return TranscriptSegment("x", "a.mp4", 10, 15, text, "ru", confidence=confidence)


def test_transcript_serialization():
    assert segment().json()["text"].startswith("Заказ")


def test_speech_range_merging_and_context():
    assert merge_speech_ranges([(1, 2), (2.5, 3), (5, 6)]) == [(1, 3), (5, 6)]
    assert expand_range(1, 10, 12, 2, 3) == (0, 12)


def test_low_confidence_and_repetition_rejected():
    assert not validate_transcript("да", -2, 0.9)[0]
    assert repetition_ratio("да да да да да да") > 0.6
    assert not validate_transcript("да да да да да да", -0.2, 0.1)[0]
    assert not validate_segment("редкая фраза", 120, -0.2, 0.1)[0]


def test_delivery_keyword_bonus_and_unknown_fallback():
    result = analyze(segment())
    assert result.primary_type == "restaurant_interaction"
    assert any("заказ" in hit for hit in result.keyword_hits)
    assert analyze(segment("Сегодня хорошая погода")).primary_type in {"generic_dialogue", "unknown_speech"}


def test_embedding_provider_fallback():
    assert DisabledEmbeddingProvider().score("текст") == {}
