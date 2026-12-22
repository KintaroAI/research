"""Task 00369. Count distinct writes and check time-dependent optimizer ownership."""
import numpy as np

import buffer_check as H
import shortstay_check as S


def test_early_block_counts_once_then_folds_into_normal_block():
    for length, n in [(7, 0), (8, 0), (31, 0), (32, 8), (63, 8), (64, 32), (95, 32), (96, 64)]:
        w = np.zeros(length, np.uint8)
        p = S.ledger(w[:0], w)
        assert (p["status"] == H.STORED).sum() == n
        assert (p["status"][:n] == H.STORED).all()
        assert (p["status"][n:] == H.LIVE).all()
        assert p["confirmed"][0] == (n or None)
        expected = [t for t in (8, 32, 64, 96) if t <= length]
        assert p["tick"].tolist() == expected
        assert p["pending"] == (expected[-1] if expected else None)


def test_inherited_run_does_not_gain_a_retroactive_first_snapshot():
    prior = np.full(49, 3, np.uint8)
    w = np.array([3]*9+[4]+[3]*32+[4], np.uint8)
    p = S.ledger(prior, w)
    assert p["tick"].tolist() == [32, 67, 91]
    assert (p["status"][:58] == H.DISCARDED).all()
    assert p["confirmed"][3] == 67
    assert p["pending"] is None


def test_early_promotion_makes_a_cold_run_resident_before_second_block():
    w = np.array([0]*31+[4]+[0]*64+[4]+[0]*8, np.uint8)
    logs, points = S.timeline(w, [31, 64, 96, 105], 4, 0, [1, 3], [100, 20], 0)
    assert np.flatnonzero(logs["cold"]).tolist() == [0, 32]
    assert np.flatnonzero(logs["evicted"] != 4).tolist() == [63]
    assert logs["evicted"][63] == 1
    assert points[31]["resident"].tolist() == [1, 3]
    assert points[31]["visible"].tolist() == [0, 3]
    assert points[64]["slow"].tolist() == [8, 0, 0, 20]
    assert points[96]["slow"][0] == 32
    assert points[105]["live"][0] == 40


def test_gate_rejects_mixed_and_incorrect_updates_even_after_three_successes():
    y = np.repeat([2, 3, 4, 5], 96)
    prior = np.array([4], np.uint8)
    w = np.full(384, 4, np.uint8).reshape(4, 96)
    w[:, 48:86] = np.array([1, 2, 0, 3])[:, None]
    assert S.admission(prior, w.ravel(), y)["passed"]
    w[0, :] = 4
    assert S.admission(prior, w.ravel(), y)["passed"]
    w[0, :35] = 1
    assert not S.admission(prior, w.ravel(), y)["passed"]
    w[0, :] = 4
    w[0, 48:86] = 2
    assert not S.admission(prior, w.ravel(), y)["passed"]


def test_reactivation_after_fresh_promotion_may_already_be_cold():
    # The new writer first confirms at step 32, then two peers displace it.
    w = np.repeat(np.array([3, 1, 0, 3], np.uint8), [64, 64, 50, 49])
    logs, points = S.timeline(w, [64, 128, 178], 4, 0, [1, 3], [80, 90], 0)
    assert points[128]["resident"].tolist() == [3, 1]
    assert points[178]["resident"].tolist() == [1, 0]
    assert logs["cold"][178]
