"""Check the greedy and sampled turns in the same attempt."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorrepeat_media as media


def example():
    # Go left and back. Sample Up on the repeated board, resume greedy and click.
    levels = np.eye(5, dtype=np.float32)[[2, 3, 1, 2, 4, 1]]
    levels[2, 0] = .999
    boards = np.asarray([[7, 0, 8], [6, 0, 8], [7, 0, 8], [1, 0, 8],
                         [0, 0, 8], [0, 16, 4], [6, 16, 4]], np.uint8)
    return dict(squares=levels[:, None, :, None, None], familiarity=np.zeros((6, 5)),
                proposed=np.array(list("LRDLCD"), "S1"), greedy=np.array(list("LRDLCD"), "S1"),
                actions=np.array(list("LRULCD"), "S1"), before=boards[:-1], after=boards[1:],
                uniform=np.random.default_rng(44101).random(6), errors=np.zeros((6, 3)),
                temperature=np.asarray([0., 0., .05, 0., 0., 0.]), reset=[True]+[False]*5,
                repeated=[False, True]+[False]*4)


def test_revisit_without_collision_starts_sampling_then_greedy():
    rows = media.shared.sampled_rows(example(), "Repeat")
    assert [r["t"] for r in rows] == [0, 0, 5, 0, 0, 0]
    assert rows[2]["a"] == "U" and rows[2]["g"] == "D"
    assert 0 < rows[2]["u"] < media.shared.odds(rows[2])[0]
    assert media.shared.odds(rows[3]).tolist() == [0, 0, 1, 0, 0]
    assert rows[5]["turn"] == 1
    assert list(media.windows(rows)) == [(0, 5, 2)]
    assert "sampled" in media.message(rows[2], rows[1])
    assert "off" in media.message(rows[3], rows[2])


@pytest.mark.parametrize("key,index,value", [("temperature", 0, .05), ("temperature", 3, .05),
                                               ("temperature", 2, 0.), ("repeated", 1, False),
                                               ("uniform", 0, .123), ("actions", 0, b"D"),
                                               ("actions", 2, b"D")])
def test_reject_corruption(key, index, value):
    data = example()
    data[key][index] = value
    with pytest.raises((ValueError, AssertionError)):
        media.shared.sampled_rows(data, "Repeat")


def test_first_draw_and_first_exit_can_be_different_attempts():
    rows = media.shared.sampled_rows(example(), "Repeat")
    first = [dict(r, goal=0) for r in rows[:3]]
    assert list(media.windows(first+rows)) == [(0, 3, 2), (3, 8, 5)]


def test_weight_rates_by_resolved_attempts():
    assert media.rate([dict(hits=1, goals=1), dict(hits=0, goals=3)]) == "25.0%"


def test_viewer_defaults_and_controls():
    src = media.template()
    assert 'compare("Trace","Repeat")' in src
    assert src.count("__DATA__") == 1 and "VM 00427" in src
    assert "Next switch off" in src and "Next sampling start" in src
    assert "Medium" not in src and "Low" not in src
    for name in ("liveNav", "testNav", "periods", "changes", "checks", "motion", "commands"):
        assert src.count(f'id="{name}"') == 1


def test_timeout_clears_sampling_even_after_last_repetition():
    n = 13
    levels = np.tile(np.array([0., 0., 0., 0., 1.]), (n, 1))
    boards = np.tile(np.array([7, 0, 8], np.uint8), (n, 1))
    boards[-1] = [4, 22, 6]
    commands = np.full(n, b"C")
    data = dict(squares=levels[:, None, :, None, None], familiarity=np.zeros((n, 5)),
                proposed=commands, greedy=commands, actions=commands, before=boards, after=boards,
                uniform=np.random.default_rng(44101).random(n), errors=np.zeros((n, 3)),
                temperature=np.array([0.]+[.05]*11+[0.]), reset=[True]+[False]*11+[True],
                repeated=[True]*n)
    rows = media.shared.sampled_rows(data, "Repeat")
    assert rows[-2]["t"] == 5 and rows[-1]["t"] == 0
    data["temperature"][-1] = .05
    with pytest.raises(ValueError):
        media.shared.sampled_rows(data, "Repeat")
