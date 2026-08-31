from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "product-core-v1"

@dataclass
class _Model:
    schema_version: str = field(default=SCHEMA_VERSION, init=False)
    def to_dict(self) -> dict[str, Any]: return asdict(self)

@dataclass
class SourceClip(_Model):
    source_file: str = ""; start: float = 0.0; end: float = 0.0; read_only: bool = True

@dataclass
class AnalysisMoment(_Model):
    moment_id: str = ""; source_file: str = ""; start: float = 0.0; end: float = 0.0
    action_score: float = 0.0; framing_score: float = 0.0; duplicate_id: str | None = None

@dataclass
class SemanticObservation(_Model):
    moment_id: str = ""; labels: list[str] = field(default_factory=list); confidence: float = 0.0
    source: str = ""

@dataclass
class TemporalAction(_Model):
    action: str = "UNKNOWN"; start: float = 0.0; end: float = 0.0; confidence: float = 0.0

@dataclass
class StoryBeat(_Model):
    beat_id: str = ""; type: str = "UNKNOWN"; start: float = 0.0; end: float = 0.0
    importance: float = 0.0; cycle_id: str | None = None; evidence: list[str] = field(default_factory=list)
    routine_penalty: float = 0.0

@dataclass
class DeliveryCycle(_Model):
    cycle_id: str = ""; pickup_start: float | None = None; dropoff_end: float | None = None
    completeness: float = 0.0; evidence: list[str] = field(default_factory=list)

@dataclass
class MusicShot(_Model):
    shot_id: str = ""; start: float = 0.0; end: float = 0.0; section: str = ""
    energy: float = 0.0; policy: str = ""

@dataclass
class EditCandidate(_Model):
    moment_id: str = ""; subwindow_id: str = ""; start: float = 0.0; end: float = 0.0; score: float = 0.0

@dataclass
class EditShot(_Model):
    shot_id: str = ""; beat_id: str = ""; source_file: str = ""; start: float = 0.0; end: float = 0.0

@dataclass
class EditPlan(_Model):
    shots: list[EditShot] = field(default_factory=list); duration: float = 0.0

@dataclass
class BoundaryQA(_Model):
    boundary_type: str = "CONTINUITY"; score: float = 0.0; dino_distance: float = 0.0; luma_delta: float = 0.0

@dataclass
class BenchmarkLabel(_Model):
    source_file: str = ""; start: float = 0.0; end: float = 0.0; label: str = ""; importance: float = 0.0
    keep_for_story: bool = False; notes: str = ""
