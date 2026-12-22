"""Task 00360. Distinguish a cold activation from the first 64 steps or the full writer lifetime."""
import numpy as np
import pytest

import temper_check as T


def test_cold_span_stays_slow_after_promotion_and_warm_return_restores_rate():
    writes = np.repeat(np.array([3, 4, 0, 4, 0, 2, 0], np.uint8), [10, 2, 96, 2, 64, 80, 3])
    events, _ = T.R.timeline(writes, [0], 3, 442, [1, 3], np.array([80, 384]), 442)
    mask = T.rates(writes, events["cold"])
    np.testing.assert_array_equal(np.flatnonzero(events["cold"]), [12, 174])
    assert mask[12:108].all() and mask[174:254].all() and mask.sum() == 176
    assert not mask[writes == 4].any()


def test_aborted_cold_run_starts_cold_again():
    writes = np.repeat(np.array([0, 4, 0, 3], np.uint8), [63, 1, 64, 2])
    events, _ = T.R.timeline(writes, [0], 3, 442, [1, 3], np.array([80, 384]), 442)
    np.testing.assert_array_equal(T.rates(writes, events["cold"]), writes == 0)
    assert events["cold"].sum() == 2 and (events["evicted"] != 4).sum() == 1


def test_spurious_midspan_reset_is_invalid():
    with pytest.raises((RuntimeError, AssertionError, ValueError)):
        T.rates(np.array([2, 2, 2, 4], np.uint8), np.array([True, False, True, False]))


def test_worst_paddle_can_improve_at_a_mean_cost_and_counts_stay_visible():
    def rows(paddle):
        return {str(t): dict(paddle=p, ball=i/10, Key=dict(choice={}, pct=dict(DF=80),
                                                        ball=dict(n=1005, hits=i)))
                for i, (p, t) in enumerate(zip(paddle, (6000, 24000, 28000), strict=True))}
    control = dict(rows=rows([50, 68, 82]), permanent=rows([50, 70, 80]))
    current = dict(rows=rows([40, 71, 73]), permanent=rows([40, 72, 74]))
    changes = T.contrast(current, control, (6000, 24000, 28000))
    live = changes["rows"]
    assert live["trade"] and live["worst_gain"] == 3 and live["mean_gain"] == -3
    assert live["current"]["ball"] == [1, 2] and live["current"]["worst_tick"] == 24000
    assert not changes["permanent"]["trade"] and changes["permanent"]["mean_gain"] == -2
    assert T.contrast(current, control, (6000,))["rows"]["current"] is None
