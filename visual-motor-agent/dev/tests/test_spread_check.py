"""Synthetic data for the independent task 00305 audit."""
import numpy as np
import pytest

import spread_check as S


def test_lag_uses_matching_site_and_order():
    z = np.random.default_rng(77).normal(size=(2, 6, 64, 4, 4))
    v = S.lag(z)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1)
    x = z[0] - z[0].mean((0, 2, 3), keepdims=True)
    expected = sum(np.outer(x[t, :, i, j], x[t+1, :, i, j])
                   for t in range(5) for i in range(4) for j in range(4))
    np.testing.assert_allclose(v[0], (expected/np.linalg.norm(expected)).ravel(), atol=1.e-15)
    with pytest.raises(ValueError):
        S.lag(np.zeros_like(z))


def test_threshold_is_strict_and_uses_only_the_prefix():
    x = np.array([.5, np.sqrt(.75)])
    total = np.zeros((3, 2))
    total[0, 0] = 7
    count = np.array([7, 0, 0])
    assert S.choose(x, total, count, "Half") == 0
    assert S.choose(x, total, count, "High") == 1
    assert S.choose(x, total, count, "Spread") == 0
    count[0] = 8
    total[0, 0] = 8
    assert S.choose(x, total, count, "Spread") == 1
    total[0, 0] = 5
    assert S.choose(x, total, count, "Spread") == 0


def test_ties_capacity_and_reading_no_allocation():
    eye = np.eye(4)
    keys = np.vstack([eye, eye[-1]])
    choices, sums = S.replay(keys, "Spread", {1, 3, 5})
    np.testing.assert_array_equal(choices, [0, 1, 2, 0, 0])
    # A negative similarity still beats an unused slot at evaluation.
    np.testing.assert_array_equal(S.classify(-eye[:1], sums).ravel(), [0, 1, 1])
    prefix, before = S.replay(keys[:3], "Spread", {1, 3})
    np.testing.assert_array_equal(prefix, choices[:3])
    np.testing.assert_array_equal(before, sums[:2])


def test_global_matching_tie_and_consecutive_errors_across_visits():
    assert S.assignment([0, 1, 2], [0, 0, 0]) == ([0, 1, 2], 1, 2)
    labels = np.repeat([0, 1, 2, 1], 4)
    selected = labels.copy()
    selected[3:5] = 2
    held = {w: np.full((4, 5), i) for i, w in enumerate(S.WORLDS)}
    row = S.scores(selected, labels, [4, 8, 12, 16], held)
    assert (row["correct"], row["longest"]) == (14, 2)
    assert row["changes"] == [1, 1, 0, 0]
    assert row["first"] == [0, 5, 3]
    assert row["matrix"][1] == [0, 3, 1]
    assert row["open"]["A"] == [5]*4


def test_pass_boundaries_are_unrounded_and_per_world():
    tests = dict(A=[852], D=[852], Discs=[973])
    assert S.passes(1616, 2, tests)
    assert not S.passes(1615, 2, tests)
    assert not S.passes(1616, 3, tests)
    for w in tests:
        assert not S.passes(1632, 0, {**tests, w: [tests[w][0]-1]})
