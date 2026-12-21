import numpy as np
import pytest
import cross_retention as R


@pytest.mark.parametrize("rule", ["A", "D"])
def test_single_lookup_solves_both(rule):
    test = R.data.exam(rule)
    previous, current = test["history"][:, :, -8], test["history"][:, :, -1]
    np.testing.assert_array_equal(R.repeat_transition(previous, current), test["future"][:, :, 6])
    with pytest.raises(ValueError):
        R.repeat_transition(previous, current*0)


def test_transitions_keep_sample_identities():
    before = np.array([True, True, False, False, True, True, True, True])
    # Last position has identical targets under both rules and is excluded.
    ah = np.full(8, 6)
    dh = np.array([8]*7+[6])
    current = np.full(8, 3)
    a = np.array([6, 6, 6, 0, 6, 6, 0, 6])
    d = np.array([8, 6, 8, 0, 3, R.S.F.BLANK, 2, 0])
    result = R.failures(ah, dh, current, a, d, before, np.ones_like(before))
    assert result["joint"] == dict(both=1, lost=4, gained=1, neither=1)
    assert result["d_errors_with_a"] == dict(shift=1, copy=1, blank=1, other=0)
    with pytest.raises(ValueError):
        R.transitions(before, before[:-1], before)


def test_open_food_targets():
    from cross_discs import cases
    _, true = cases()
    turned, hit, missed = R.food(true)
    assert hit.shape == (1024, 2) and hit.all() and not missed.any()
    assert turned.dtype == bool and turned.sum() == 854
