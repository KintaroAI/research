"""Task 00329. Check blocked gradients without dropping routing observations."""
import numpy as np
import pytest

import selective_check as C


def test_first_six_frames_excluded_and_all_31_adjacent_pairs_checked():
    labels = np.zeros(105, np.uint8)
    labels[:6] = 2
    labels[40] = 1  # Returning immediately leaves the two endpoints equal for most windows.
    mixed = C.crossed(labels)
    np.testing.assert_array_equal(np.flatnonzero(mixed), np.arange(40, 72)-37)
    assert not mixed[0] and not mixed[-1]


def test_uniform_draws_are_by_segment_then_slot_with_one_generator():
    chosen = np.tile(np.arange(3, dtype=np.uint8), 6)
    mixed = np.zeros(len(chosen), bool)
    mixed[[1, 2, 6, 12, 13]] = True
    arms = C.masks(chosen, mixed, (0, 46, 55))
    np.testing.assert_array_equal(np.flatnonzero(arms["Matched"] == 3), [1, 6, 8, 9, 13])
    np.testing.assert_array_equal(arms["Pure"] == 3, mixed)
    for a in arms.values():
        np.testing.assert_array_equal(a[a != 3], chosen[a != 3])
    assert C.masks(chosen, np.zeros_like(mixed), (0, 46, 55))["Matched"].tolist() == chosen.tolist()


def test_skipped_both_losses_inactive():
    actual = np.array([2, 3, 0], np.uint8)
    loss = np.array([[0., 1.], [-1., -1.], [2., 0.]], np.float32)
    C.validate_costs(loss, actual)
    for i, j, value in ((0, 1, -1), (1, 0, 0), (1, 1, -.5), (2, 0, np.nan)):
        bad = loss.copy()
        bad[i, j] = value
        with pytest.raises(ValueError):
            C.validate_costs(bad, actual)


def test_skip_does_not_change_any_moment_or_clock(tmp_path):
    initial = np.zeros((3, 1), np.float32), np.zeros((3, 2, 1), np.float32), np.full(3, 900480)
    writes = np.array([1, 3, 3], np.uint8)
    ids = np.array([1])

    def record(tick, m):
        steps = initial[2]+np.array([0, int(tick != 0), 0])
        np.savez(tmp_path/f"{tick}.npz", indices=ids, values=initial[0], moments=m, steps=steps)

    args = tmp_path, writes, ids, initial, (0, 38, 40)
    for tick in args[-1]:
        record(tick, initial[1])
    assert C.checkpoints(*args)[40][2].tolist() == [900480, 900481, 900480]
    changed = initial[1].copy()
    changed[1, 0] = .01
    record(40, changed)
    with pytest.raises(AssertionError):
        C.checkpoints(*args)


def test_thresholds_use_only_late_d_and_require_both_controls():
    mixed = np.zeros(47963, bool)
    mixed[:100] = True
    kept = np.where(mixed, 3, 1).astype(np.uint8)

    def result(d, food=50):
        rows = {}
        for t in C.O.SAVES:
            p = dict(D=d if t in C.O.LAST else 0, A=80, joint=68, Discs=food)
            rows[str(t)] = dict(auto=p, passed=p["D"] >= 80 and food >= 45)
        return C.summarize(rows, kept, mixed)

    arms = dict(Pure=result(82), All=result(77), Matched=result(80))
    trial = C.decision(arms, {}, "Ten")
    assert trial["advance"] and trial["gaps"]["Matched"]["mean_d"] == 2
    assert arms["Pure"]["counts"] == [0, 47863, 0] and arms["Pure"]["updates"] == 47863
    assert arms["Pure"]["pure"] == [0, 47863, 0, 0] and arms["Pure"]["mixed"] == [0, 0, 0, 100]
    arms["Matched"] = result(80.01)
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Matched"], arms["Pure"] = result(80), result(82, 44.99)
    assert not C.decision(arms, {}, "Ten")["advance"]
    arms["Pure"]["counts"] = [1, 47862, 0]
    with pytest.raises(ValueError):
        C.decision(arms, {}, "Ten")
