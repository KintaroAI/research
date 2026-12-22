"""Synthetic opening errors exercise both the online and independent rules."""
import json

import numpy as np
import pytest

import five_check
import threeskills as T


def simulate(rows):
    totals = np.array(rows, np.float32)
    costs = np.repeat(totals[:, :, None]/2, 2, axis=2)
    live = T.Alarm()
    actual = np.array([live.observe(c) for c in costs], np.uint8)
    expected, events = T.reconstruct(costs)
    np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(live.count, np.bincount(actual, minlength=5))
    for i in range(5):
        assert live.total[i] == sum(totals[actual == i, i].tolist())
    assert json.loads(json.dumps(events)) == events
    return actual, events


def test_quarter_stays_on_exact_threshold():
    rows = [[4, 1, 1, 1, 1], [3, 4, 4, 4, 4], [2.99, 4, 4, 4, 4]]
    writers, events = simulate(rows)
    assert writers.tolist() == [1, 1, 0] and not events
    costs = np.array(rows, np.float32)[:, :, None].repeat(2, axis=2)
    assert T.decisions("Quarter", costs).tolist() == [1, 1, 0]


@pytest.mark.parametrize("n,error,expected", [(31, 4, 0), (32, 3, 0), (32, 3.01, 1)])
def test_alarm_on_prior_episodes_only(n, error, expected):
    writers, events = simulate([[1]*5]*n + [[error, 7, 7, 7, 7]])
    assert writers[-1] == expected and len(events) == expected
    if expected:
        alarm = events[0]
        assert (alarm["episode"], alarm["decision"], alarm["reason"]) == (33, 16024, "untouched")
        assert alarm["counts"] == [32, 0, 0, 0, 0]


def test_normal_trained_alternative_precedes_untouched():
    rows = [[2, 10, 10, 10, 10]]*32 + [[10, 1, 10, 10, 10]]*32
    writers, events = simulate(rows + [[6, 4, 5, 7, 7]])
    assert writers[-1] == 0
    assert events[0]["reason"] == "trained" and events[0]["proposal"] == 1
    assert events[0]["means"] == [2, 1, None, None, None]
    writers, events = simulate(rows + [[6.01, 4, 5, 7, 7]])
    assert writers[-1] == 2 and events[0]["reason"] == "untouched"


def test_all_used_no_eligible_alternative_keeps_writer():
    rows = [[1 if i == j else 9 for i in range(5)] for j in range(5) for _ in range(32)]
    writers, events = simulate(rows + [[4]*5])
    assert writers[-1] == 4 and events[0]["reason"] == "keep"


def test_lowest_error_eligible_alternative_breaks_ties_by_index():
    rows = [[2 if i == j else 9 for i in range(5)] for j in range(3) for _ in range(32)]
    rows.extend([[9, 9, 9, 1, 9]]*32)
    writers, events = simulate(rows + [[5, 4, 4, 3.5, 5]])
    assert writers[-1] == 1 and events[0]["reason"] == "trained"


def test_forced_retention_requires_trained_d_and_no_absence_dip():
    rows = {str(t):{name:{"pct":{"A":80, "D":80}} for name in five_check.NAMES} for t in T.SAVES}
    report = dict(rows=rows, old_failures=[], late_failures=[])
    writers = np.zeros(192, np.uint8)
    assert not T.primary(writers, report)["passed"]
    writers[95] = 2
    test = T.primary(writers, report)
    assert test["passed"] and test["trained_d"] == [dict(writer=2, reached=48000, failures=[])]
    rows["84000"]["Third"]["pct"]["D"] = 79
    assert not T.primary(writers, report)["passed"]
    rows["72000"]["First"]["pct"]["A"] = 79
    assert T.primary(writers, report)["a_failures"] == [72000]


def test_invalid_evidence_rejected():
    costs = np.full((1, 5, 2), np.nan, np.float32)
    with pytest.raises(ValueError):
        T.Alarm().observe(costs[0])
    with pytest.raises(ValueError):
        T.reconstruct(costs)
