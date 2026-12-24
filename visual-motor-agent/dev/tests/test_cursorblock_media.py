"""Saved trajectory playback, including obstacle contacts and a paired first-move test."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorblock_media as m


def test_edges_collisions_and_missed_clicks_are_separate():
    assert m.event((7, 0, 6), "L") == "Collision"
    assert m.event((7, 0, 6), "U") == "Moved"
    assert m.event((7, 0, 6), "C") == "Missed click"
    assert m.event((6, 0, 5), "L") == "Board edge"
    assert m.event((6, 0, 5), "U") == "On target"
    assert m.event((6, 0), "U") == "On target"
    assert m.event((0, 0, 6), "C") == "Clicked"


def test_live_override_and_refresh_are_visible():
    squares = np.zeros((4, 4, 5, 8, 8), np.float32)
    squares[:3, :, 2] = .5
    squares[1, :, 0] = .4
    squares[3, :, 4] = .6
    visits = np.zeros((4, 5), np.float64)
    visits[1, 2] = 1+2**(-.25)
    boards = np.array([[7, 0, 6], [7, 0, 6], [1, 0, 6], [0, 0, 6], [0, 8, 4]])
    data = dict(squares=squares, actions=np.array(list("LULC"), "S1"),
                proposed=np.array(list("LLLC"), "S1"), familiarity=visits, before=boards[:-1],
                after=boards[1:], reset=[True, False, False, False], errors=np.zeros((4, 3)))
    rows = m.live_rows(data, "Explorer")
    assert [r["result"] for r in rows] == ["Collision", "Moved", "On target", "Clicked"]
    assert rows[1]["p"] == "L" and rows[1]["a"] == "U" and rows[3]["turn"] == 4
    with pytest.raises(AssertionError):
        m.live_rows(data, "Ordinary")
    boards[-1, 2] = 6
    with pytest.raises(ValueError, match="refresh"):
        m.live_rows(data, "Explorer")


def blocked(start, commands, cursors):
    b = np.array([[c, *start[1:]] for c in cursors])
    h = len(commands)
    return m.blocked_trial(start, np.array(list(commands), "S1"), b, h,
                           np.zeros((h, 5)), np.full((h, 4, 9), 128, np.uint8))


def test_two_free_openings_are_insufficient_for_two_shortest_solutions():
    first, second = m.world.trials()[:2]
    a = blocked(first, "ULC", [7, 1, 0, 0])
    b = blocked(second, "LUC", [7, 6, 0, 0])
    late = blocked(second, "LLUC", [7, 6, 6, 0, 0])
    bump = blocked(first, "LULC", [7, 7, 1, 0, 0])
    assert a["old"] == [128*36]*3
    assert m.pair_result([a, b]) == (True, True)
    assert m.pair_result([a, late]) == (True, False)
    assert m.pair_result([bump, b]) == (False, False)
    with pytest.raises(ValueError, match="paired"):
        m.pair_result([b, b])
    with pytest.raises(ValueError, match="response"):
        blocked(first, "LUC", [7, 6, 0, 0])


def test_clips_include_first_override_before_first_collision_and_final_move():
    rows = [dict(result="Moved", a="R", p="R") for _ in range(100)]
    rows[7]["p"] = "C"
    rows[26]["result"] = "Collision"
    clips = m.stories({"Explorer": rows})
    indices = [i for lo, hi in clips for i in range(lo, hi)]
    assert {7, 26, 99}.issubset(indices)
    assert sorted(set(indices)) == indices
