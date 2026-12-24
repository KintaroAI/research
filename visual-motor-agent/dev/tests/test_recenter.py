"""Invariants of translation with a frozen affine classifier."""
import numpy as np
import pytest

from movecheck import layouts
from recenter import complement
import recenter_correct as correction


def test_geometry_and_exclusions():
    excluded, _ = layouts()
    pairs = complement(excluded)
    assert len(pairs) == 852
    assert np.count_nonzero(pairs[:, 0] % 6 == pairs[:, 1] % 6) == 36
    assert not set(map(tuple, pairs)) & set(map(tuple, excluded))
    np.testing.assert_array_equal(pairs, complement(excluded[::-1]))
    for invalid in (excluded[1], [-1, 0], [0, 36], [12, 12]):
        bad = excluded.copy()
        bad[0] = invalid
        with pytest.raises(ValueError):
            complement(bad)


def test_translation_recovers_a_common_shift_without_changing_weights():
    rng = np.random.default_rng(74)
    held = rng.normal(size=(8, 12))
    pool = rng.normal(size=(7, 12))
    w = rng.normal(size=(13, 4))
    copy = w.copy()
    delta = rng.normal(size=12)
    taught = held @ w[:-1] + w[-1]
    result = correction.center(held+delta, w, pool.mean(0), (pool+delta).mean(0))
    np.testing.assert_allclose(result["scores"], taught)
    np.testing.assert_array_equal(result["pred"], taught.argmax(1))
    np.testing.assert_array_equal(w, copy)
    np.testing.assert_allclose(result["offset"], -delta @ w[:-1])
    # A different held board cannot affect the correction or another decision.
    held[0] += 20
    changed = correction.center(held+delta, w, pool.mean(0), (pool+delta).mean(0))
    np.testing.assert_array_equal(changed["offset"], result["offset"])
    np.testing.assert_array_equal(changed["scores"][1:], result["scores"][1:])


def test_matched_mean_changes_nothing_and_cannot_restore_spread():
    x = np.eye(4)
    reader = np.vstack((x, np.zeros(4)))
    mean = x.mean(0)
    shrunk = mean + (x-mean) / 8
    result = correction.center(shrunk, reader, mean, shrunk.mean(0))
    assert not result["shift"].any()
    np.testing.assert_array_equal(result["scores"], shrunk)
    np.testing.assert_allclose(result["scores"].std(0), x.std(0)/8)
    tied = correction.center(np.zeros_like(x), reader, mean, mean)
    assert not tied["pred"].any()


def test_paired_count_and_equal_direction_cutoffs():
    pairs, labels = layouts()
    held, truth = pairs[:180], labels[:180]
    native = np.full_like(truth, 4)
    fixed = truth.copy()
    vertical = np.flatnonzero(truth < 2)
    horizontal = np.flatnonzero(truth >= 2)
    fixed[vertical[:6]] = 2
    centered = truth.copy()
    check = correction.compare(held, truth, native, fixed, centered, truth, 0)
    assert check["material"] and check["strong"] and check["gained"] == 6
    centered[horizontal[0]] = 0
    check = correction.compare(held, truth, native, fixed, centered, truth, 0)
    assert not check["material"] and not check["strong"] and check["lost"] == 1
    assert check["native"]["balanced"] == 0 and check["hits"] == 0
