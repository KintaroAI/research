"""Small synthetic checks of selected examples and replay counts."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cursorpractice_media as media


def test_shared_route_keeps_both_old_and_new_markers_until_click():
    teaching = np.array([[1, 2, 2, 1], [2, 2, 3, 0],
                         [7, 0, 0, 1], [6, 0, 0, 0], [0, 0, 8, 0]], np.uint8)
    blocks = np.array([[9, 9], [9, 15], [10, 10], [10, 10], [10, 18]], np.uint8)
    rows = media.example_route(teaching, blocks)
    assert [x["t"] for x in rows] == [3, 4, 5]
    assert "".join(x["a"] for x in rows) == "LUC"
    assert rows[-1]["z"] == [0, 8, 18]
    blocks[3, 0] = 11
    with pytest.raises(ValueError, match="changed early"):
        media.example_route(teaching, blocks)
    blocks[2] = 6
    with pytest.raises(ValueError, match="unobstructed"):
        media.example_route(teaching, blocks)


def test_control_example_never_favors_the_new_method_by_construction():
    a, b = dict(h=[0]), dict(h=[4])
    assert media.select_clear(dict(clear=[a, a, b], prior_clear=[a, b, a])) == 1
    assert media.select_clear(dict(clear=[a, b, a], prior_clear=[a, a, b])) == 1
    assert media.select_clear(dict(clear=[a, b], prior_clear=[a, b])) == 0


def test_control_checks_click_timing_and_initial_move():
    rows = [dict(h=[3], b=[[7, 0, 1]], a="LUC")]*180
    report = dict(n=180, hit=180, first_click=0, teacher=180)
    media.check_clear(rows, report)
    with pytest.raises(ValueError, match="differs"):
        media.check_clear(rows, dict(report, first_click=1))


def pair(solved=False, direct=False):
    left = dict(h=[3] if solved else [0], b=[[7, 0, 6], [1 if solved or direct else 7, 0, 6]])
    right = dict(h=[3], b=[[7, 0, 1], [6, 0, 1]])
    return [left, right]


def test_selected_pair_ranks_solutions_ahead_of_direct_openings_and_ties_by_time():
    f = {a: {t: dict(block=pair()*36) for t in media.TICKS} for a in media.ARMS}
    assert media.select_pair(f) == dict(arm="Ordinary", t=media.END, q=0)
    f["Explorer"][500]["block"] = pair(direct=True)*36
    assert media.select_pair(f) == dict(arm="Explorer", t=500, q=0)
    f["Ordinary"][0]["block"][20:22] = pair(solved=True)
    assert media.select_pair(f) == dict(arm="Ordinary", t=0, q=10)
    f["Explorer"][12000]["block"][20:22] = pair(solved=True)
    assert media.select_pair(f) == dict(arm="Explorer", t=12000, q=10)
    f["Ordinary"][0]["block"][0:2] = pair(direct=True)
    assert media.select_pair(f) == dict(arm="Ordinary", t=0, q=10)
