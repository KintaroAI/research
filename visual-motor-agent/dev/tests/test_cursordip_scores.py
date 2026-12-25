"""Task 00443. Recount reductions, renewals and wrong clicks from confirmed hits."""
import numpy as np
import pytest

from cursordip_scores import reduced

BASE, DIP = 3.e-6, 1.5e-6


def test_reduction_covers_hit_and_three_following_decisions_with_renewal():
    hit = np.zeros(11, bool)
    hit[[1, 3, 10]] = True
    wrong = np.zeros_like(hit)
    wrong[[4, 8]] = True
    rates = np.array([BASE] + [DIP]*6 + [BASE]*3 + [DIP], np.float32)
    row = reduced(hit, wrong, rates)
    assert row == dict(base=4, dipped=7, triggers=3, renewals=1, following=4, wrong_click=1,
                       fraction=7/11, mean_rate=(4*BASE+7*DIP)/11)
    assert row["dipped"] == row["triggers"]+row["following"]
    assert row["following"]+row["renewals"] == 5


def test_no_hits_and_final_turn_hit():
    hit = np.array([False])
    assert reduced(hit, ~hit, np.array([BASE], np.float32))["dipped"] == 0
    row = reduced(~hit, hit, np.array([DIP], np.float32))
    assert row["dipped"] == row["triggers"] == 1
    assert row["following"] == row["renewals"] == 0


def test_separate_windows_touch_without_renewal():
    hit = np.array([True, False, False, False]*2)
    row = reduced(hit, ~hit, np.full(8, DIP, np.float32))
    assert row["renewals"] == 0
    assert row["wrong_click"] == row["following"] == 6
    assert row["mean_rate"] == DIP


@pytest.mark.parametrize("bad", (np.array([BASE, DIP, DIP, DIP, DIP], np.float32),
                                 np.array([DIP, DIP, DIP, DIP, BASE]),
                                 np.array([DIP, DIP, DIP, DIP, DIP], np.float32),
                                 np.array([4.5e-6]*4+[BASE], np.float32)))
def test_reject_shift_wrong_precision_extension_or_boost(bad):
    hit = np.array([True, False, False, False, False])
    with pytest.raises(AssertionError):
        reduced(hit, ~hit, bad)


def test_cannot_count_same_click_both_ways():
    hit = np.array([True, False])
    with pytest.raises(ValueError, match="Inconsistent clicks"):
        reduced(hit, hit, np.full(2, DIP, np.float32))
