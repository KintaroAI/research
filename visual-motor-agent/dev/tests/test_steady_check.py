"""Task 00330. Verify startup, resetting pauses and budget comparisons."""
import numpy as np
import pytest

import steady_check as C


def test_opening_is_immediate_and_exactly_31_are_suppressed():
    choices = np.repeat([0, 1, 2], [1, 32, 35]).astype(np.uint8)
    np.testing.assert_array_equal(np.flatnonzero(~C.pauses(choices)), [0, 32, 64, 65, 66, 67])
    with pytest.raises(ValueError):
        C.pauses(np.array([0, 3], np.uint8))


def test_short_return_resets_even_if_endpoints_match_and_no_future_changes_result():
    choices = np.repeat([1, 0, 1, 2], [40, 1, 40, 4]).astype(np.uint8)
    expected = np.array([len(set(choices[max(0, i-31):i+1])) > 1 for i in range(len(choices))])
    np.testing.assert_array_equal(C.pauses(choices), expected)
    for i in range(1, len(choices)):
        np.testing.assert_array_equal(C.pauses(choices[:i]), expected[:i])


def test_matched_counts_and_persistent_generator_through_checkpoints():
    choices = np.repeat([0, 1, 2, 1], [48, 54, 34, 55]).astype(np.uint8)
    ticks = (0, 105, 150, 37+len(choices))
    arms = C.masks(choices, ticks)
    np.testing.assert_array_equal(arms["All"], choices)
    rng = np.random.default_rng(329)
    sampled = choices.copy()
    for lo, hi in ((0, 68), (68, 113), (113, 191)):
        for slot in range(3):
            ix = np.arange(lo, hi)[choices[lo:hi] == slot]
            n = (arms["Steady"][ix] == 3).sum()
            sampled[rng.choice(ix, n, replace=False)] = 3
    np.testing.assert_array_equal(sampled, arms["Matched"])
    assert (arms["Steady"] == 3).sum() == 93


def test_both_gains_and_all_readings_required():
    def arm(d, passed=True):
        return dict(mean_d=d, mean_joint=71, advance=passed, counts=[3, 5, 7], updates=15)
    arms = dict(All=arm(81), Matched=arm(80), Steady=arm(83))
    assert C.decision(arms, {}, "Ten")["advance"]
    arms["Steady"] = arm(83, False)
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Steady"], arms["Matched"] = arm(83), arm(81.01)
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Steady"]["counts"] = [7, 5, 3]
    with pytest.raises(ValueError):
        C.decision(arms, {}, "Ten")
