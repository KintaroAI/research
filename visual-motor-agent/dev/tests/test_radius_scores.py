"""Confusion counts, recovery timing and the prospective decision."""
import numpy as np
import pytest

import radius_scores as R


def path(*lengths):
    labels = np.repeat(np.arange(len(lengths), dtype=np.uint8), lengths)
    return labels, np.tile(labels[23:-8], (4, 1))


def test_mixed_uses_visible_decision_label_at_both_cuts():
    labels, choices = path(64, 500, 64)
    rows = R.score(labels, choices)
    assert tuple(rows) == ("Guard", "Radius", "Ratio", "Nearest")
    r = rows["Radius"]
    assert r["pure"] == np.diag([33, 469, 33]).tolist()
    assert r["mixed"] == np.diag([8, 31, 23]).tolist()
    assert r["changes"] == r["switches"] == 2 and r["lags"] == [0, 0]
    assert r["passed"] and not r["errors"]


def test_pure_wrong_counts_and_streaks_break_on_mixed():
    labels, choices = path(48, 48, 48)
    choices[2, :] = 2
    r = R.score(labels, choices)["Ratio"]
    assert r["pure"] == [[0, 0, 17], [0, 0, 17], [0, 0, 17]]
    assert r["mixed"] == [[0, 0, 8], [0, 0, 31], [0, 0, 23]]
    assert r["errors"] == 34 and r["longest"] == 17 and not r["passed"]
    assert r["lags"] == [-1, 0] and r["changes"] == 0


def test_final_short_run_counts_and_pool_respects_film_boundaries():
    labels, choices = path(70, 15)
    a = R.score(labels, choices)["Guard"]
    assert a["lags"] == [-1] and not a["passed"]
    b = R.score(*path(48, 48, 48))["Guard"]
    r = R.pool([a, b])
    assert r["pure"] == np.diag([56, 17, 17]).tolist()
    assert np.sum(r["mixed"]) == 77
    assert r["lags"] == [-1, 0, 0] and r["unresolved"] == 1
    assert r["changes"] == 3 and r["within31"] == r["within100"] == 2


def test_each_represented_rule_and_exact_thresholds():
    def check(d=99, longest=8, lags=None):
        counts = np.array([[d, 0, 100-d], [0, 0, 0], [0, 0, 1000]])
        return R.summarize(counts, np.zeros((3, 3), int), longest, 0, lags or [31]*19+[-1])
    assert check()["passed"]
    assert not check(98)["passed"]
    assert not check(longest=9)["passed"]
    late = check(lags=[31]*18+[32, 100, 101, -1])
    assert not late["passed"] and late["within31"] == 18 and late["within100"] == 20


def test_half_the_pooled_errors_and_both_groups_pass():
    def row(guard, radius, passed=True):
        return {"Guard": {"errors": guard}, "Radius": {"errors": radius, "passed": passed}}
    results = dict(Develop=row(0, 999, False), Rapid=row(10, 6), Three=row(4, 1))
    assert R.advance(results)
    assert not R.advance({**results, "Three": row(3, 1)})
    assert not R.advance({**results, "Three": row(4, 0, False)})
    assert not R.advance(dict(Rapid=row(0, 0), Three=row(0, 0)))


def test_cannot_skip_or_shift_labels():
    labels, paths = path(48, 48)
    with pytest.raises(ValueError):
        R.score(labels[:-1], paths)
    paths[1, 2] = 3
    with pytest.raises(ValueError):
        R.score(labels, paths)
