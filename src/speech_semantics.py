from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .speech import TranscriptSegment, repetition_ratio


PROTOTYPES: dict[str, tuple[str, ...]] = {
    "restaurant_interaction": ("заказ", "номер", "готов", "готовится", "подождите", "ресторан"),
    "pickup_interaction": ("забрать", "получить", "пакет", "заказ"),
    "customer_interaction": ("клиент", "адрес", "домофон", "подъезд", "этаж"),
    "delivery_handoff": ("передать", "отдать", "приятного аппетита", "спасибо"),
    "personal_commentary": ("я думаю", "сейчас", "еду", "расскажу", "работа"),
    "waiting": ("ждать", "ожидание", "подождите", "сколько ждать"),
    "emotional_reaction": ("ужас", "ничего себе", "офигеть", "смешно", "ха-ха"),
    "conflict": ("претензия", "почему", "не буду", "жалоба"),
}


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


def analyze(segment: TranscriptSegment) -> SemanticResult:
    text = segment.text.lower()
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
    primary = best if accepted and lexical >= 0.22 else "unknown_dialogue"
    hits = sorted({h for values in hits_by_type.values() for h in values})
    return SemanticResult(segment.id, primary, [primary] if primary != "unknown_dialogue" else [], confidence,
                          hits, {"asr_confidence": segment.confidence, "lexical_context": lexical,
                                 "dialogue_coherence": round(coherence, 3)}, accepted)


class DisabledEmbeddingProvider:
    name = "disabled"

    def score(self, text: str) -> dict[str, float]:
        return {}
