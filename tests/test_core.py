from pathlib import Path

import pytest

from src.candidates import merge_intervals
from src.io_utils import ensure_output_not_inside_input
from src.models import Candidate, Interval, fps_value
from src.story import build


def test_fps_fraction():
    assert fps_value("30000/1001") == pytest.approx(29.970, rel=1e-3)


def test_interval_merge():
    merged = merge_intervals([Interval(5, 8), Interval(1, 3), Interval(3.5, 6)], gap=1)
    assert [(x.start, x.end) for x in merged] == [(1, 8)]


def test_output_safety(tmp_path: Path):
    source = tmp_path / "card"
    source.mkdir()
    with pytest.raises(ValueError):
        ensure_output_not_inside_input(source, source / "Result")
    ensure_output_not_inside_input(source, tmp_path / "Result")


def test_story_is_chronological_and_bounded():
    items = [Candidate("b", "b.mp4", 10, 20, 80), Candidate("a", "a.mp4", 0, 10, 90)]
    result = build(items, 15)
    assert [x.source_name for x in result] == ["a.mp4", "b.mp4"]
    assert sum(x.duration for x in result) >= 15

