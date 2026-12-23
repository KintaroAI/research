"""Thresholds, final decisions, copy costs and mixed-world boundaries for Task 00406."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tencontest_scores as s


def test_rotating_pairs_need_a_fixed_trio():
    left = s.shares(np.array([50, 45, 5]+[0]*7))
    right = s.shares(np.array([5, 45, 50]+[0]*7))
    assert left["top2"] == 95 and right["k95"] == 2
    assert s.coverage([left, right]*3) == dict(k=3, sets=[[0, 1, 2]], broad=False)
    broad = s.shares(np.array([50, 42]+[1]*8))
    result = s.coverage([broad]*6)
    assert result["k"] == 5 and result["broad"]
    assert len(result["sets"]) == 56


def test_time_and_membership():
    assert s.mixed(np.array([32, 2000, 2001, 2031, 2032])).tolist() == [False, False, True, True, False]
    ids = np.array([[3, 2, 1], [2, 3, 0], [0, 2, 8]])
    assert s.pairs(ids)[0] == dict(pair=[2, 3], n=2, pct=200/3)
    out = s.tenures(ids[:, :2])
    assert out["n"] == 2
    assert out["longest"] == out["first"] == dict(first=32, last=33, ticks=2, pair=[2, 3])
    assert out["last"]["last"] == 34


def test_time_intervals_use_outgoing_pair():
    trace = s.Trace.__new__(s.Trace)
    trace.ticks = np.array([2000, 2016, 2032])
    trace.writes = np.array([[0, 1]]*1969+[[0, 2]]*16+[[2, 0]]*16)
    trace.ids = np.array([[0, 1, 2], [0, 2, 4], [2, 0, 5]])
    trace.after = np.array([[0, 2], [2, 0], [5, 0]])
    trace.errors = np.ones((3, 3))
    trace.mean = trace.copy = trace.flat = np.ones(3)
    trace.admit = np.array([True, False, True])
    trace.flip = ~trace.admit
    obj = trace.section(2000, 2032, world="Breakout")
    assert obj["steps"] == [32, 0, 32]+[0]*7
    assert obj["admissions"] == obj["flips"] == 1
    assert obj["wins"][5] == 1 and obj["steps"][5] == 0
    assert sum(trace.section(2000, 2032, split=True)["steps"]) == 62
    assert trace.section(2000, 2032, split=False)["trials"] == 1


def test_copy_compares_the_last_known_frame_against_all_eight():
    frames = np.zeros((300, 2, 2), np.uint8)
    frames[28] = 255
    values, flat = s.baseline_costs(frames, np.arange(1, 257))
    np.testing.assert_array_equal(values, flat)
    assert values[28] == 1 and all(values[20:28] == .125)
    assert values.sum() == 2


def test_flat_uses_only_the_most_common_input_shade():
    frames = np.zeros((300, 2, 2), np.uint8)
    frames[40, 0, 0] = 255
    frames[41:] = 255
    copy, flat = s.baseline_costs(frames, np.arange(1, 257))
    assert copy[40] == .75 and flat[40] == 1
    assert flat[41] == 0


def test_partial_skill_must_surpass_both_controls_twice():
    zero = dict.fromkeys(s.KEYS, 0.)
    tests = {t: dict(forced=[dict(pct=dict(zero)) for i in range(10)],
                     Copy=dict(pct=dict(zero, food=3.))) for t in s.SAVES}
    tests[0]["forced"][0]["pct"]["A"] = 4.
    tests[s.SAVES[-7]]["forced"][2]["pct"]["A"] = 30.
    for t in s.SAVES[-2:]:
        tests[t]["forced"][0]["pct"].update(A=13.9, food=12.9, ball=2.)
        tests[t]["forced"][1]["pct"].update(A=10., food=13., ball=1.)
    tests[s.END]["forced"][2]["pct"]["A"] = 30.
    got = s.achievements(tests)["evidence"]
    assert got["A"]["passed"] == got["food"]["passed"] == [1]
    assert got["ball"]["passed"] == [0]
