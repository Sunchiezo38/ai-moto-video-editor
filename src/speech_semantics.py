from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

from .speech import TranscriptSegment, repetition_ratio


PROTOTYPES: dict[str, tuple[str, ...]] = {
    "restaurant_interaction": ("заказ номер", "заказ готов", "готовится", "еще не готов", "ресторан", "магазин"),
    "pickup_interaction": ("забрать заказ", "получить заказ", "передают заказ", "вот пакет", "заказ забрал"),
    "customer_interaction": ("здравствуйте доставка", "вам заказ", "клиент", "спуститесь"),
    "delivery_handoff": ("вот ваш заказ", "приятного аппетита", "держите заказ", "передал заказ"),
    "building_access": ("какой подъезд", "у подъезда", "какой этаж", "домофон", "код домофона", "откройте"),
    "address_search": ("не могу найти", "где ваш дом", "поиск адреса", "адрес", "куда подъехать"),
    "personal_commentary": ("я думаю", "сейчас", "еду", "расскажу", "работа"),
    "waiting": ("нужно подождать", "сколько ждать", "буду ждать", "еще не готово", "не готов"),
    "emotional_reaction": ("ужас", "ничего себе", "офигеть", "смешно", "ха-ха"),
    "conflict": ("претензия", "почему", "не буду", "жалоба"),
}

NAVIGATION_PATTERNS = (
    "поверните налево", "поверните направо", "продолжайте движение", "маршрут перестроен",
    "маршрут построен", "вы прибыли", "пункт назначения", "начните движение", "развернитесь",
    "держитесь правее", "держитесь левее", "съезд", "через 100 метров", "через 300 метров",
    "через 50 метров", "через 500 метров",
)
ARRIVAL_PATTERNS = ("вы прибыли", "пункт назначения")
DEPARTURE_PATTERNS = ("маршрут построен", "начните движение")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip()


def navigation_evidence(text: str) -> tuple[bool, list[str], list[str]]:
    normalized = normalize_text(text)
    hits = [phrase for phrase in NAVIGATION_PATTERNS if phrase in normalized]
    hints = (["possible_arrival_signal"] if any(x in normalized for x in ARRIVAL_PATTERNS) else [])
    hints += (["possible_departure_signal"] if any(x in normalized for x in DEPARTURE_PATTERNS) else [])
    return bool(hits), hits, hints


def repetition_counts(segments: list[TranscriptSegment]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for segment in segments:
        normalized = normalize_text(segment.text)
        if normalized:
            counts[normalized] = counts.get(normalized, 0) + 1
    return counts


@dataclass(slots=True)
class SemanticResult:
    transcript_id: str
    primary_type: str
    tags: list[str]
    confidence: float
    keyword_hits: list[str]
    score_breakdown: dict[str, float]
    accepted: bool

    def json(self) -> dict:
        return asdict(self)


def analyze(segment: TranscriptSegment, repeated_count: int = 1) -> SemanticResult:
    text = normalize_text(segment.text)
    is_navigation, nav_hits, structural_hints = navigation_evidence(text)
    if is_navigation:
        repetition_penalty = min(0.8, max(0, repeated_count - 1) * 0.2)
        return SemanticResult(segment.id, "navigation_prompt", structural_hints,
                              round(max(0.2, segment.confidence * 0.9 - repetition_penalty), 3), nav_hits,
                              {"asr_confidence": segment.confidence, "navigation_lexical": 1.0,
                               "navigation_repetition_penalty": repetition_penalty}, segment.accepted)
    tokens = re.findall(r"[\wа-яё]+", text)
    scores: dict[str, float] = {}
    hits_by_type: dict[str, list[str]] = {}
    for event, phrases in PROTOTYPES.items():
        hits = [phrase for phrase in phrases if phrase in text]
        hits_by_type[event] = hits
        scores[event] = min(1.0, len(hits) * 0.22 + (0.10 if len(tokens) >= 5 and hits else 0))
    best = max(scores, key=scores.get) if scores else "unknown_dialogue"
    lexical = scores.get(best, 0.0)
    coherence = min(1.0, len(tokens) / 10) * (1 - min(0.8, repetition_ratio(text)))
    confidence = round(segment.confidence * 0.45 + lexical * 0.40 + coherence * 0.15, 3)
    accepted = segment.accepted and confidence >= 0.30
    primary = best if accepted and lexical >= 0.22 else ("generic_dialogue" if len(tokens) >= 3 else "unknown_speech")
    hits = sorted({h for values in hits_by_type.values() for h in values})
    return SemanticResult(segment.id, primary, [primary] if primary not in {"generic_dialogue", "unknown_speech"} else [], confidence,
                          hits, {"asr_confidence": segment.confidence, "lexical_context": lexical,
                                 "dialogue_coherence": round(coherence, 3)}, accepted)


class DisabledEmbeddingProvider:
    name = "disabled"

    def score(self, text: str) -> dict[str, float]:
        return {}
