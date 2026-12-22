"""Independent CPU checks for the task 00307 audit."""
import numpy as np
import pytest

import centering_check as C


def test_products_match_explicit_pairs_and_local_means():
    z = np.random.default_rng(307).normal(size=(2, 6, 64, 4, 4))
    keys, mask = C.centered(z)
    assert not mask.any()
    np.testing.assert_array_equal(keys[0], C.S.lag(z))
    for j, x in enumerate((z[1] - z[1].mean(0), z[1, 1:] - z[1, :-1]), 1):
        raw = sum(np.outer(x[t, :, a, b], x[t+1, :, a, b])
                  for t in range(len(x)-1) for a in range(4) for b in range(4))
        np.testing.assert_allclose(keys[j, 1], raw.ravel()/np.linalg.norm(raw), atol=1.e-14)


def test_zero_products_fall_back_by_example_and_method():
    z = np.broadcast_to(np.arange(16).reshape(4, 4), (3, 6, 64, 4, 4)).copy()
    z[1, 3:] += 1  # One isolated change, so no adjacent nonzero differences.
    z[2] += np.arange(6)[:, None, None, None]
    keys, mask = C.centered(z)
    np.testing.assert_array_equal(mask, [[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    np.testing.assert_array_equal(keys[1, 0], keys[0, 0])
    np.testing.assert_array_equal(keys[2, :2], keys[0, :2])
    with pytest.raises(ValueError):
        C.centered(np.zeros_like(z))


def test_saved_fallback_and_method_order_are_checked():
    class Identity:
        def codes(self, x):
            return x

    x = np.random.default_rng(44).normal(size=(3, 6, 64, 4, 4))
    x[0] = np.arange(16).reshape(4, 4)
    keys, mask = C.centered(x)
    np.testing.assert_array_equal(C.verify_keys(Identity(), x, keys, mask), [0, 1, 1])
    with pytest.raises(AssertionError):
        C.verify_keys(Identity(), x, keys[[0, 2, 1]], mask)
    mask[1, 0] = False
    with pytest.raises(AssertionError):
        C.verify_keys(Identity(), x, keys, mask)
