import json

import numpy as np

from src.render import build_loudnorm_filter, parse_loudnorm
from src.speech import TranscriptSegment
from src.speech_semantics import analyze, navigation_evidence, normalize_text, repetition_counts
from src.proxy_registry import visual_similarity
from src.production_index import atomize_segments


def speech(text: str) -> TranscriptSegment:
    return TranscriptSegment("id", "source.mp4", 0, 3, text, "ru", confidence=.8)


def test_navigation_prompt_and_weak_arrival_hint():
    result = analyze(speech("Через 300 метров поверните направо"))
    assert result.primary_type == "navigation_prompt"
    assert "customer_interaction" not in result.tags
    arrival = analyze(speech("Вы прибыли в пункт назначения"))
    assert "possible_arrival_signal" in arrival.tags


def test_navigation_repetition_penalty():
    item = speech("Поверните направо")
    assert analyze(item, 4).confidence < analyze(item, 1).confidence


def test_delivery_semantic_examples():
    assert analyze(speech("Здравствуйте, заказ номер семь еще готовится")).primary_type == "restaurant_interaction"
    assert analyze(speech("Мне нужно забрать заказ и получить пакет")).primary_type == "pickup_interaction"
    assert analyze(speech("Здравствуйте, доставка, я у подъезда")).primary_type == "customer_interaction"
    assert analyze(speech("Вот ваш заказ, спасибо, приятного аппетита")).primary_type == "delivery_handoff"
    assert analyze(speech("Какой подъезд и какой этаж, домофон работает?")).primary_type == "building_access"
    assert analyze(speech("Заказ едет через мост")).primary_type not in {"restaurant_interaction", "delivery_handoff"}
    assert analyze(speech("Спасибо большое")).primary_type not in {"restaurant_interaction", "delivery_handoff"}
    assert analyze(speech("Обычная неоднозначная фраза")).primary_type in {"generic_dialogue", "unknown_speech"}


def test_normalization_and_repetition_count():
    items = [speech("Поверните направо!"), speech("  поверните   направо ")]
    assert repetition_counts(items)[normalize_text(items[0].text)] == 2


def test_visual_similarity_and_drift_policy_helper():
    frame = np.arange(64, dtype=np.float32)
    assert visual_similarity(frame, frame) == 1.0
    assert visual_similarity(frame, frame[::-1]) < 0


def test_loudnorm_parser_and_pass2_builder():
    stderr = 'prefix {"input_i":"-17.2","input_tp":"-2.0","input_lra":"8.1","input_thresh":"-27.0","target_offset":"0.1","output_i":"-16.0","output_tp":"-1.5","output_lra":"7.5","output_thresh":"-26.0"} suffix'
    measured = parse_loudnorm(stderr)
    assert measured["input_i"] == -17.2
    assert measured["output_i"] == -16.0
    filter_value = build_loudnorm_filter(measured)
    assert "measured_I=-17.2" in filter_value
    assert "linear=true" in filter_value


def test_long_asr_segment_is_atomized_at_word_gap():
    value = {"id": "s", "source": "a", "start": 0, "end": 100, "text": "all", "language": "ru",
             "words": [{"start": 0, "end": 1, "word": " начало", "probability": .9},
                       {"start": 1.1, "end": 2, "word": " речи", "probability": .9},
                       {"start": 20, "end": 21, "word": " доставка", "probability": .9}],
             "accepted": True}
    result = atomize_segments([value])
    assert len(result) == 2
    assert result[1]["text"] == "доставка"
