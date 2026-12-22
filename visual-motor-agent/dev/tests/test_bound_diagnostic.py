"""Task 00338. Hold the opening bank constant even on long runs of requests."""
import numpy as np
import pytest

import bound_diagnostic as B


def test_only_high_mature_centers_raise_cutoff_and_equality_passes():
    counts = np.array([32, 32, 31, 32])
    high = np.array([16, 17, 31, 32])
    sums = np.diag([31., 24., 30., 10.])
    np.testing.assert_array_equal(B.thresholds(sums, counts, high), [.5, .75, .5, .5])
    # Slot 0 has a better raw cosine for the first high observation, but is incompatible.
    keys = np.array([[.8, .6, 0., 0.], [.8, .6, 0., 0.], [np.sqrt(7)/4, .75, 0., 0.],
                     [.8, 0., .6, 0.], [np.sqrt(3)/2, 0., 0., .5]])
    flags = np.array([False, True, True, True, True])
    before = sums.copy()
    row = B.static([(0, keys[:2]), (2, keys[2:])], flags, sums, counts, high)
    np.testing.assert_allclose(row["best"], [.8, .6, .75, .6, .5])
    assert row["Fixed"].all()
    np.testing.assert_array_equal(row["Radius"], [True, False, True, True, True])
    B.check(row, keys, flags, sums, counts, high)
    np.testing.assert_array_equal(sums, before)
    row["Radius"][1] = True
    with pytest.raises(AssertionError):
        B.check(row, keys, flags, sums, counts, high)


def test_stricter_bound_applies_to_the_best_match_only():
    # The runner-up clears its floor but cannot rescue a refused best match.
    sums = np.diag([31., 10.])
    counts = high = np.array([32, 32])
    keys = np.array([[.8, .6], [.8, .6]])
    flags = np.array([True, False])
    row = B.static([(0, keys)], flags, sums, counts, high)
    B.check(row, keys, flags, sums, counts, high)
    np.testing.assert_allclose(row["best"], [.8, -1.])
    np.testing.assert_array_equal(row["Fixed"], [True, False])
    assert not row["Radius"].any()


def test_mixed_windows_do_not_affect_admission_or_quantiles():
    labels = np.repeat([0, 1, 2], [33, 31, 32])
    groups = B.pure(labels)
    np.testing.assert_array_equal(np.flatnonzero(groups["D"]), [0, 1])
    np.testing.assert_array_equal(np.flatnonzero(groups["A"]), [64])
    assert not groups["Discs"].any()
    best = np.zeros(65)
    best[:2] = [.6, .8]
    record = dict(best=best, Fixed=best >= .5, Radius=best >= .75)
    row = B.describe(record, groups["D"])
    np.testing.assert_allclose([row[k] for k in ("min", "q01", "median", "q99", "max")],
                               [.6, .602, .7, .798, .8])
    assert row["total"] == row["Fixed"]["accepted"] == 2
    assert row["Radius"] == dict(accepted=1, fraction=.5, pct=50.)
    with pytest.raises(ValueError, match="pure"):
        B.describe(record, groups["Discs"])
