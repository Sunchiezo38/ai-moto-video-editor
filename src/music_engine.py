from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import atomic_json
from .music_analyzer import analyze_music

TAXONOMY = ["ESTABLISHING", "ROAD_CRUISE", "ROAD_ACTION", "HERO_ACTION", "OVERTAKE", "LANE_SPLIT",
            "CORNER", "ACCELERATION", "BRAKE_OR_STOP", "TRAFFIC", "SCENIC", "CITY", "NIGHT",
            "TRANSITIONAL", "PICKUP", "HANDOFF", "HUMAN_INTERACTION", "INDOOR", "DETAIL", "BIKE_DETAIL",
            "WAITING", "EMOTIONAL", "UNEXPECTED", "GENERIC_HIGH_MOTION", "GENERIC_LOW_MOTION"]


def _section(time: float, duration: float) -> tuple[str, str]:
    x = time / max(duration, .001)
    if x < .09: return "intro", "establish"
    if x < .28: return "verse_1", "develop"
    if x < .49: return "chorus_1", "peak"
    if x < .65: return "verse_2", "contrast"
    if x < .88: return "chorus_2", "peak"
    return "outro", "release"


def build_music_template(track: Path, output: Path, seed: int = 20260826) -> dict[str, Any]:
    analysis = analyze_music(track)
    beats = [0.0] + [float(x) for x in analysis.beats if 0 < x < analysis.duration] + [analysis.duration]
    beat_period = 60 / max(analysis.bpm, 1)
    energy = np.asarray(analysis.rms_normalized, dtype=float)
    energy_times = np.asarray(analysis.rms_times, dtype=float)
    sections, phrases = [], []
    boundaries = [0, .09, .28, .49, .65, .88, 1]
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        start, end = a * analysis.duration, b * analysis.duration
        name, role = _section((start + end) / 2, analysis.duration)
        sections.append({"section_id": f"section_{i+1:02}", "name": name, "edit_role": role,
                         "start": round(start, 4), "end": round(end, 4)})
    phrase_span = beat_period * 8
    p = 0.0
    while p < analysis.duration - .05:
        end = min(analysis.duration, p + phrase_span)
        phrases.append({"phrase_id": f"phrase_{len(phrases)+1:03}", "start": round(p, 4), "end": round(end, 4)})
        p = end
    # Director policy intentionally mixes half-beat through phrase spans.
    pattern = [1, 2, 4, 2, 1, 4, 8, 2, 12, 1, 2, 16, 4, 24]
    slots, cursor, index = [], 0.0, 0
    while cursor < analysis.duration - .03:
        section, role = _section(cursor, analysis.duration)
        mult = pattern[index % len(pattern)]
        if role == "peak": mult = [1, 2, 1, 2, 4, 1, 2, 4][index % 8]
        elif role in {"establish", "release"}: mult = [8, 4, 8, 6][index % 4]
        requested = beat_period * mult
        end = min(analysis.duration, cursor + requested)
        duration = end - cursor
        midpoint = (cursor + end) / 2
        eidx = int(np.argmin(np.abs(energy_times - midpoint))) if len(energy_times) else 0
        e = float(energy[eidx]) if len(energy) else .5
        if role == "peak": preferred = ["HERO_ACTION", "OVERTAKE", "LANE_SPLIT", "CORNER", "ROAD_ACTION"]
        elif role in {"establish", "release"}: preferred = ["SCENIC", "CITY", "ROAD_CRUISE", "ESTABLISHING"]
        elif role == "contrast": preferred = ["PICKUP", "HUMAN_INTERACTION", "HANDOFF", "TRAFFIC", "DETAIL"]
        else: preferred = ["ROAD_ACTION", "ROAD_CRUISE", "CITY", "TRAFFIC"]
        source = {1: "beat", 2: "half_bar", 4: "one_bar", 8: "two_bars"}.get(mult, "custom_anchor_span")
        slots.append({"slot_id": f"slot_{index+1:04}", "timeline_start": round(cursor, 4),
                      "timeline_end": round(end, 4), "duration": round(duration, 4), "required": index % 13 != 5,
                      "duration_source": source, "music": {"section": section, "edit_role": role,
                      "phrase_id": f"phrase_{min(len(phrases), int(cursor/phrase_span)+1):03}",
                      "anchor_in": "downbeat" if index % 4 == 0 else "beat", "anchor_salience": round(.65 + .3*e, 4),
                      "energy": round(e, 4), "impact_offset": round(duration * (.55 if role == "peak" else .0), 4)},
                      "content_request": {"preferred_types": preferred, "motion_target": round(.35 + .6*e, 4),
                      "action_target": round(.25 + .7*e, 4), "visual_quality_min": .45, "framing_quality_min": .45},
                      "edit_request": {"transition_in": "hard_cut", "transition_out": "hard_cut",
                      "effect_budget": .35 if role == "peak" else .15, "allow_speed_ramp": role == "peak",
                      "allow_source_audio": False}})
        cursor, index = end, index + 1
    music_dir = output / "analysis" / "music"
    fingerprint = hashlib.sha256(track.read_bytes()).hexdigest()
    atomic_json(music_dir / "track_analysis.json", {**analysis.json(), "sha256": fingerprint, "engine_version": "music-template-v1"})
    atomic_json(music_dir / "beat_grid.json", {"bpm": analysis.bpm, "beats": beats})
    atomic_json(music_dir / "phrase_map.json", {"phrases": phrases})
    atomic_json(music_dir / "section_map.json", {"sections": sections})
    atomic_json(music_dir / "energy_map.json", {"times": analysis.rms_times, "energy": analysis.rms_normalized})
    atomic_json(music_dir / "edit_intent_map.json", {"policy": "moto_dynamic_v1", "sections": sections, "taxonomy": TAXONOMY})
    document = {"schema_version": "1.0", "track": str(track.resolve()), "track_sha256": fingerprint,
                "duration": analysis.duration, "bpm": analysis.bpm, "seed": seed, "slots": slots}
    atomic_json(output / "timelines" / "music_slot_timeline.json", document)
    return document
