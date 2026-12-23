import numpy as np
import pytest

import livecool as C


def test_strict_threshold_and_refresh():
    gate = C.Cooldown()
    assert gate.allow()
    gate.observed([.1, 0.])
    assert gate.allow()
    gate.observed([.08, .021])
    for _ in range(7):
        assert not gate.allow()
    assert gate.allow()
    gate.observed([.1, .001])
    assert not gate.allow()


def test_recount_and_truncated_last_pause():
    losses = np.zeros((18, 2), np.float32)
    losses[[1, 9, 17]] = .08
    assert C.mask(losses).tolist() == [False]*2+[True]*7+[False]+[True]*7+[False]
    losses[8] = .09
    with pytest.raises((ValueError, RuntimeError), match="skipped"):
        C.mask(losses)


def test_independent_recount_matches_policy():
    rng = np.random.default_rng(391)
    gate = C.Cooldown()
    losses = rng.uniform(0, .07, (1000,2)).astype(np.float32)
    skip = []
    for x in losses:
        skip.append(not gate.allow())
        if skip[-1]:
            x.fill(0)
        else:
            gate.observed(x)
    np.testing.assert_array_equal(skip, C.mask(losses))
