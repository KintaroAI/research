"""Task 00356. Check recency, cold starts, interruption and per-specialist access."""
import numpy as np

import resident_check as R


def trace(writes, ticks, active=4, age=0, live=0):
    return R.timeline(np.array(writes, np.uint8), ticks, active, age, [1, 3],
                      np.array([90, 80], np.int64), live)


def test_euler_includes_initial_exit_from_f_and_returns_to_f():
    order = R.order()
    np.testing.assert_array_equal(order[:9], [3, 2, 1, 0, 3, 0, 4, 0, 5])
    assert order[-1] == 5
    np.testing.assert_array_equal(np.bincount(order), [10]*6)
    seq = np.r_[5, order]
    edges = np.bincount(6*seq[:-1]+seq[1:], minlength=36).reshape(6, 6)
    np.testing.assert_array_equal(edges, 2*(1-np.eye(6, dtype=int)))


def test_abandoned_cold_writer_does_not_evict_or_keep_a_clock():
    events, checkpoints = trace([2]*63+[4]+[2]*64, (0, 63, 64, 65, 127, 128))
    np.testing.assert_array_equal(np.flatnonzero(events["cold"]), [0, 64])
    np.testing.assert_array_equal(np.flatnonzero(events["evicted"] < 4), [127])
    assert events["evicted"][127] == 1
    np.testing.assert_array_equal(checkpoints[63]["resident"], [1, 3])
    np.testing.assert_array_equal(checkpoints[63]["visible"], [2, 3])
    assert checkpoints[63]["live"][2] == 63 and checkpoints[64]["slow"][2] == 0
    assert checkpoints[65]["live"][2] == 1 and checkpoints[127]["slow"][2] == 0
    np.testing.assert_array_equal(checkpoints[128]["resident"], [3, 2])
    assert checkpoints[128]["slow"][2] == 32 and checkpoints[128]["live"][2] == 64


def test_warm_access_without_promotion_preserves_order():
    log, checkpoints = trace([1]*63+[2]*64, (0, 63, 127))
    assert checkpoints[63]["live"][1] == 153 and checkpoints[63]["slow"][1] == 90
    assert log["evicted"][-1] == 1
    np.testing.assert_array_equal(log["residents"][-1], [3, 2])


def test_warm_promotion_changes_the_victim_and_evicted_clock_restarts():
    log, snapshots = trace([1]*64+[2]*64+[3], (64, 128, 129))
    np.testing.assert_array_equal(snapshots[64]["resident"], [3, 1])
    assert snapshots[64]["slow"][1] == 122
    assert log["evicted"][127] == 3 and log["cold"][128]
    assert snapshots[129]["live"][3] == 1 and snapshots[129]["slow"][3] == 0


def test_preserve_incoming_f_tail():
    log, snapshots = trace([3]*6+[4], (0, 5, 6, 7), active=3, age=442, live=138)
    assert not log["cold"].any() and (log["evicted"] == 4).all()
    assert snapshots[5]["slow"][3] == 80 and snapshots[6]["slow"][3] == 112
    assert snapshots[7]["live"][3] == 112


def test_access_needs_four_correct_specialists_and_no_mixed_commits():
    labels = np.repeat(np.array([3, 2, 4, 5], np.uint8), 800)
    prior = np.full(32, 4, np.uint8)
    raw = R.KEY[labels].astype(np.uint8)
    writes = R.SLOT[labels].astype(np.uint8)
    writes[np.arange(len(labels)) % 800 < 31] = 4
    logs = dict(cold=np.zeros(len(labels), bool), evicted=np.full(len(labels), 4, np.uint8))
    assert R.coverage(prior, writes, raw, labels, logs)["access"]
    writes[:800] = 4
    assert not R.coverage(prior, writes, raw, labels, logs)["access"]
    writes[:800] = 2
    result = R.coverage(prior, writes, raw, labels, logs)
    assert result["mixed"]["committed"] == 31 and not result["access"]


def test_both_pair_scores_must_qualify_at_screen():
    query = dict(joint=50, DF=50, D=65, E=65, Discs=40)
    row = dict(Key=dict(pct=query, ball=dict(hits=0, n=100), paddle=dict(hits=45, n=100)))
    R.grade(row)
    assert row["screen"] and not row["passed"]
    query["DF"] = 49.99
    R.grade(row)
    assert not row["screen"]
