"""Independent fixtures for the CPU audit of task 00304."""
import numpy as np
import pytest

import keys_check as K


def test_direction_reversal_and_per_example_scramble():
    rng = np.random.default_rng(999)
    z = rng.normal(size=(2, 6, 64, 4, 4))
    perm = np.stack([np.arange(5, -1, -1), np.arange(6)])
    lag, static, shuffled = K.features(z, perm).reshape(2, 3, 64, 64).swapaxes(0, 1)
    np.testing.assert_allclose(shuffled[0], lag[0].T, atol=1.e-15)
    np.testing.assert_allclose(shuffled[1], lag[1])
    np.testing.assert_allclose(static, static.swapaxes(1, 2))
    assert not np.allclose(lag[0], lag[0].T)
    changed = z + rng.normal(size=(2, 1, 64, 1, 1))
    result = K.features(changed, perm)
    np.testing.assert_allclose(result, K.features(z, perm), atol=1.e-15)
    np.testing.assert_allclose(np.linalg.norm(result, axis=-1), 1)


def test_prefix_and_empty_tie():
    keys = np.array([[[1., 0.]], [[1., 0.]], [[0., 1.]]])
    sums = K.centroids(keys, np.array([2, 1, 1]), (1, 2, 3))
    query = np.array([[[-1., 0.]], [[1., 0.]], [[0., 1.]]])
    expected = np.array([[[2, 2, 2]], [[1, 1, 1]], [[1, 2, 1]]], np.uint8)
    np.testing.assert_array_equal(K.route(sums, query), expected, strict=True)
    with pytest.raises(ValueError):
        K.route(np.zeros_like(sums), query)


def test_teacher_both_errors_and_ties():
    loss = np.array([[[0, 4], [2, 1], [3, 0]], [[1, 0], [0, 1], [0, 0]]], np.float32)
    np.testing.assert_array_equal(K.winners(loss), [1, 2])
    for bad in (np.nan, np.inf, -1):
        loss[0, 2, 0] = bad
        with pytest.raises(ValueError):
            K.winners(loss)


def test_decisions_independent_and_inclusive():
    ref = dict(joint=62, D=82, Discs=47)
    lag = dict(joint=60, D=80, Discs=45)
    assert K.decisions(ref, lag, dict(joint=50), dict(joint=49)) == (True, True)
    assert K.decisions(ref, lag, dict(joint=40), dict(joint=50.01)) == (True, False)
    for k in lag:
        assert K.decisions({**ref, k: ref[k]+.01}, lag, dict(joint=0), dict(joint=0)) == (False, True)
