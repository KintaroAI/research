"""Task 00366. Delayed contributions, memory clocks and two-view decisions."""
import numpy as np

import journey_check as J


def replay(indices, ticks):
    old = dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
               counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 64, 64, 64]], np.int64),
               mapping=np.array([[3, 0, 1, 2]], np.uint8), chosen=np.ones(31, np.uint8))
    return J.route(np.eye(6)[indices], np.ones(len(indices), bool), old, ticks)[0]


def test_recruitment_charges_once_and_first_guard_adds_only_31():
    r = replay([4]*127, (0, 31, 32, 63, 94, 95, 127))
    np.testing.assert_array_equal(r["age"], [0, 0, 1, 32, 63, 64, 96])
    np.testing.assert_array_equal(r["waiting"], [0, 31, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(r["pending_flags"], [0, 0, 0, 31, 31, 32, 32])
    np.testing.assert_array_equal(r["counts"][:, 4], [0, 0, 1, 1, 1, 32, 64])
    np.testing.assert_array_equal(r["high"][:, 4], r["counts"][:, 4])
    np.testing.assert_array_equal(r["sums"][:, 4, 4], r["counts"][:, 4])
    np.testing.assert_array_equal(np.flatnonzero(r["incorporated"]), np.arange(31, 95))


def test_interruption_clears_preceding_block_but_preserves_recruitment():
    r = replay([4]*94+[1]*95, (0, 32, 94, 95, 125, 126, 188, 189))
    assert r["age"][3] == 0 and not r["pending"][3].any()
    assert r["counts"][-1, 4] == 1 and r["counts"][-1, 1] == 96
    assert r["writes"][125] == 0 and r["writes"][124] == 4
    assert r["incorporated"].sum() == 33 and r["promoted"].sum() == 1


def test_failed_agreement_clears_accumulator_and_next_block_can_win():
    r = replay([4, 5]*16+[5]*32, (0, 31, 32, 33, 64))
    np.testing.assert_array_equal(r["waiting"], [0, 31, 0, 1, 0])
    assert r["rejected"][31] and r["split"][63] and r["age"][-1] == 1
    assert not r["agreement_sum"][-1].any()
    assert r["held"].sum() == 63


def test_cold_unconfirmed_writer_does_not_drop_moments():
    prior = np.full(32, 4, np.uint8)
    opening = [None, (None, None, np.array([101, 102, 103]))]
    w = np.array([4]*31+[3]*64+[0]*63+[4]+[0]*64, np.uint8)
    points, logs = J.timeline(prior, opening, w, (0, 32, 95, 158, 159, 223), 32, 1)
    np.testing.assert_array_equal(points[32]["live"], [0, 102, 0, 103])
    np.testing.assert_array_equal(points[158]["resident"], [1, 3])
    np.testing.assert_array_equal(points[158]["visible"], [0, 3])
    np.testing.assert_array_equal(points[223]["resident"], [3, 0])
    np.testing.assert_array_equal(points[223]["slow"], [32, 0, 0, 134])
    np.testing.assert_array_equal(np.flatnonzero(logs["cold"]), [95, 159])
    assert logs["evicted"][222] == 1 and (logs["evicted"][:222] == 4).all()


def test_short_success_cannot_replace_late_accuracy_or_pure_access():
    live = {str(t): dict(screen=True, passed=True) for t in J.TICKS}
    slow = {k: v.copy() for k, v in live.items()}
    full = dict(safe=True, access=True, guarded=True)

    def verdict():
        return J.decision(live, slow, dict(safe=True), full, False)
    assert verdict()["advance"]
    slow["52000"]["passed"] = False
    assert not verdict()["advance"] and verdict()["permanent_failed"] == [52000]
    slow["52000"]["passed"] = True
    full["guarded"] = False
    assert not verdict()["advance"]
    full["guarded"] = True
    del slow["52596"]
    assert not verdict()["advance"]
