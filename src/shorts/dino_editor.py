"""DINO-backed decisions used by the short-form editor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import numpy as np


@dataclass
class ShortCandidate:
    candidate_id: str; story_beat_id: str; source_file: str; start: float; end: float
    story_score: float; action_score: float; semantic_clarity: float; crop_quality: float; embedding: list[float]
    dino_recent_novelty: float = 0.0; dino_story_novelty: float = 0.0; dino_global_novelty: float = 0.0
    same_scene_penalty: float = 0.0; same_location_penalty: float = 0.0; near_duplicate_penalty: float = 0.0
    boundary_compatibility: float = 0.5; information_density: float = 0.5; score: float = 0.0
    crop_center_x: float = 0.5; crop_confidence: float = 0.0; focus_class: str = "GENERIC"; subwindow_rank: int = 0

    @property
    def dino_novelty(self) -> float:
        return (self.dino_recent_novelty + self.dino_story_novelty + self.dino_global_novelty) / 3
    @dino_novelty.setter
    def dino_novelty(self, value: float) -> None:
        self.dino_recent_novelty = self.dino_story_novelty = self.dino_global_novelty = value
    @property
    def duplicate_penalty(self) -> float: return self.near_duplicate_penalty
    @duplicate_penalty.setter
    def duplicate_penalty(self, value: float) -> None: self.near_duplicate_penalty = value


class ShortFormMatcher:
    """The planner's actual score: DINO changes the candidate it returns."""
    WEIGHTS = {"story": .14, "action": .16, "semantic": .12, "crop": .10, "boundary": .08, "density": .08,
               "dino_recent_novelty": .12, "dino_story_novelty": .08, "dino_global_novelty": .08,
               "same_scene": .02, "same_location": .01, "near_duplicate": .11}
    @staticmethod
    def _sims(vector: np.ndarray, others: Iterable[np.ndarray]) -> list[float]:
        v = np.asarray(vector, dtype=np.float32); norm = np.linalg.norm(v) + 1e-8
        return [float(v @ x / (norm * np.linalg.norm(x) + 1e-8)) for x in others]
    def score(self, candidate: ShortCandidate, recent: list[np.ndarray], dino_enabled: bool = True, *,
              story_history: list[np.ndarray] | None = None, global_memory: list[np.ndarray] | None = None,
              same_scene: bool = False, same_location: bool = False) -> float:
        recent_sims = self._sims(np.asarray(candidate.embedding), recent)
        story_sims = self._sims(np.asarray(candidate.embedding), story_history or [])
        global_sims = self._sims(np.asarray(candidate.embedding), global_memory or [])
        top = max(recent_sims, default=0.0)
        candidate.dino_recent_novelty = 1 - top; candidate.dino_story_novelty = 1 - max(story_sims, default=0.0)
        candidate.dino_global_novelty = 1 - max(global_sims, default=0.0); candidate.near_duplicate_penalty = max(0.0, top - .92)
        candidate.same_scene_penalty = float(same_scene); candidate.same_location_penalty = float(same_location)
        w = self.WEIGHTS
        base = w["story"]*candidate.story_score + w["action"]*candidate.action_score + w["semantic"]*candidate.semantic_clarity + w["crop"]*candidate.crop_quality + w["boundary"]*candidate.boundary_compatibility + w["density"]*candidate.information_density
        dino = w["dino_recent_novelty"]*candidate.dino_recent_novelty + w["dino_story_novelty"]*candidate.dino_story_novelty + w["dino_global_novelty"]*candidate.dino_global_novelty - w["same_scene"]*candidate.same_scene_penalty - w["same_location"]*candidate.same_location_penalty - w["near_duplicate"]*candidate.near_duplicate_penalty
        candidate.score = base + (dino if dino_enabled else 0.0); return candidate.score
    def choose(self, candidates: list[ShortCandidate], recent: list[np.ndarray], dino_enabled: bool = True, **context) -> ShortCandidate:
        if not candidates: raise ValueError("ShortFormMatcher needs at least one candidate")
        return max(candidates, key=lambda item: self.score(item, recent, dino_enabled, **context))


def rank_hooks(candidates: list[ShortCandidate]) -> list[ShortCandidate]:
    for c in candidates: c.score = .18*c.story_score + .20*c.action_score + .14*c.semantic_clarity + .13*c.crop_quality + .10*c.information_density + .25*c.dino_novelty
    return sorted(candidates, key=lambda item: (-item.score, item.candidate_id))


def tracked_crop(center_x: float, confidence: float, frame_width: int = 1920, crop_width: int = 608) -> tuple[int, bool]:
    eligible = confidence >= .35; center_x = center_x if eligible else .5
    return int(max(0, min(frame_width-crop_width, center_x*frame_width-crop_width/2))), eligible


def validate_dino_config(config: dict) -> None:
    unknown = set(config) - set(ShortFormMatcher.WEIGHTS)
    if unknown: raise ValueError(f"unused DINO matcher config: {sorted(unknown)}")
