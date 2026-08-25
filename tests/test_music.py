from pathlib import Path

import pytest

from src.audio_mix import db_to_gain, duck_gain_at, duck_volume_expression, mix_diagnostics
from src.music_analyzer import discover_music, energy_valleys, snap_to_beat


def test_music_discovery_cyrillic_spaces(tmp_path: Path):
    track = tmp_path / "музыка тест.mp3"
    track.write_bytes(b"x")
    assert discover_music(tmp_path) == [track]


@pytest.mark.parametrize("values,tier", [([.1, .9], 1), ([.3, .9], 2), ([.49, .9], 3), ([.8, .9], 4)])
def test_energy_valley_tiers(values, tier):
    result = energy_valleys(values)
    assert result[0]["tier"] == tier
    assert all(x["relative_energy"] == x["relative_energy"] for x in result)


def test_energy_valley_short_and_nan():
    assert energy_valleys([float("nan")])[0]["tier"] == 4


def test_beat_snap_is_conservative_and_dialogue_safe():
    assert snap_to_beat(1.1, [1.0], .15, False) == (1.0, -100)
    assert snap_to_beat(1.1, [1.0], .15, True) == (1.1, 0)
    assert snap_to_beat(1.3, [1.0], .15, False) == (1.3, 0)


def test_duck_envelope_has_soft_attack_release():
    regions = [(1, 2)]
    normal, ducked = db_to_gain(-12), db_to_gain(-26)
    assert duck_gain_at(.7, regions) == pytest.approx(normal)
    assert ducked < duck_gain_at(.9, regions) < normal
    assert duck_gain_at(1.5, regions) == pytest.approx(ducked)
    assert ducked < duck_gain_at(2.3, regions) < normal
    assert "between" in duck_volume_expression(regions)
    diagnostics = mix_diagnostics(5, regions, 5)
    assert diagnostics["average_music_gain_db_during_speech"] < diagnostics["average_music_gain_db_outside_speech"]
