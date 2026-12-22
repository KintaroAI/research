"""Task 00341. Calibration timing, blocked writes, reversed replacement and gates."""
import numpy as np
import pytest
import torch

import retire_check as R


def opening():
    return dict(sums=np.array([[[10., 0.], [24., 0.], [14., 0.]]]),
                counts=np.array([[10, 32, 14]]), high=np.array([[0, 32, 2]]),
                chosen=np.full(31, 2, np.uint8))


def test_aggregate_uses_ratio_of_totals_and_excludes_skips_and_unpaired():
    old = opening()
    pair = R.peers(old["counts"][0], old["high"][0])
    np.testing.assert_array_equal(pair, [2, 3, 0, 3])
    proposed = np.array([0, 0, 1, 2, 2], np.uint8)
    writer = np.array([0, 0, 1, 2, 3], np.uint8)
    data = dict(writer=writer, peer=pair[writer],
                self_loss=np.array([[1, 0], [8, 1], [-1, -1], [1, 1], [-1, -1]], np.float32),
                peer_loss=np.array([[10, 0], [1, 0], [-1, -1], [3, 1], [-1, -1]], np.float32))
    result = R.totals(proposed, writer, data)
    assert result["retire"] == 0 and result["ratio"] == [1.1, None, 2.]
    assert result["samples"] == [2, 0, 1] and result["writes"] == [2, 1, 1]
    assert result["blocked_by_slot"] == [0, 0, 1] and result["no_peer"] == 1
    data["peer_loss"][-1] = 0
    with pytest.raises(ValueError):
        R.totals(proposed, writer, data)


def test_skipped_observations_dont_change_peer_weights():
    starts, active = R.writer_runs(np.array([3, 0, 0, 3, 0, 3, 2, 3, 3, 2, 0, 3], np.uint8))
    np.testing.assert_array_equal(starts, [1, 6, 10])
    np.testing.assert_array_equal(active, [0, 2, 0])


@pytest.mark.parametrize("retire", (0, 2))
def test_commit_keeps_three_slots_merges_old_centers_and_learns_immediately(retire):
    old = opening()
    survivor = 2-retire
    keys = np.tile([0., 1.], (33, 1))
    rec = R.route(keys, np.ones(33, bool), old, (0, 31, 32, 33), retire, survivor)
    assert rec["commit"] == 32 and np.all(rec["chosen"][:31] == 255)
    assert rec["sums"].shape == (4, 3, 2)
    for field in ("counts", "sums", "high"):
        np.testing.assert_array_equal(rec[field][1], old[field][0])
        np.testing.assert_array_equal(rec[field][2, survivor], old[field][0, 0]+old[field][0, 2])
    np.testing.assert_array_equal(rec["sums"][2, retire], keys[31])
    np.testing.assert_array_equal(rec["counts"][:, retire], [old["counts"][0, retire]]*2+[1, 2])
    np.testing.assert_array_equal(R.updates(old["chosen"], rec), [3]*31+[retire]*2)


def test_abandoned_streak_cannot_trigger_reset():
    old = opening()
    keys = np.tile([0., 1.], (64, 1))
    keys[31] = [1., 0.]
    rec = R.route(keys, np.ones(64, bool), old, (0, 63, 64), 2, 0)
    assert rec["commit"] == 64 and rec["held"].sum() == 62
    np.testing.assert_array_equal(R.updates(old["chosen"], rec), [3]*63+[2])


def test_reset_keeps_clocks_and_both_moments_of_surviving_slots():
    old = np.zeros((3, 2), np.float32), np.zeros((3, 2, 2), np.float32), np.array([1, 2, 3])
    base = dict(weights=torch.arange(4), moments=torch.arange(8).reshape(2, 4), updates=900480)
    v, m, steps = R.recycled(old, base, np.array([1, 3]), 2)
    np.testing.assert_array_equal(v, [[0, 0], [0, 0], [1, 3]])
    np.testing.assert_array_equal(m[2], [[1, 3], [5, 7]])
    np.testing.assert_array_equal(m[:2], old[1][:2])
    np.testing.assert_array_equal(steps, [1, 2, 900480])
    np.testing.assert_array_equal(old[2], [1, 2, 3])


def test_paired_gate_can_be_triggered_by_the_reverse_arm_alone():
    rows = {arm: dict(proceed=False, sustained=False) for arm in R.ARMS}
    assert not R.decision(rows, 6000)["proceed"]
    with pytest.raises(ValueError):
        R.decision(rows, 48000)
    rows["Higher"]["proceed"] = True
    assert R.decision(rows, 6000)["proceed"] and not R.decision(rows, 6000)["advance"]
    rows["Higher"]["sustained"] = True
    assert R.decision(rows, 48000)["advance"]
