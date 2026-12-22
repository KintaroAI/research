"""Task 00335. Admission at capacity, consequences of a refusal and score checks."""
import numpy as np
import pytest

import veto_check as C


def test_refusal_is_distinct_from_preference_and_no_compatible_slot():
    key = np.array([1., 0.])
    centers = np.array([[.8, .6], [.78, np.sqrt(1-.78**2)], [1., 0.]])
    counts, high = np.ones(3, int), np.array([0, 0, 1])
    assert C.admit(key, False, centers, counts, high, 1) == (1, .8)
    assert C.admit(key, False, centers, counts, high, 2) == (0, .8)
    assert C.admit(key, True, centers, counts, high*0, 2) == (255, -1.)
    slot, score = C.admit(-key, False, centers, counts, high, 1)
    assert slot == 255 and score < 0


def test_refusal_breaks_the_preference_and_jumps_no_statistics():
    old = dict(sums=np.array([[[1., 0.], [1., 0.]]]), counts=np.ones((1, 2), int),
               high=np.zeros((1, 2), int), chosen=np.array([1], np.uint8))
    keys = np.array([[0., 1.], [1., 0.]])
    r = C.route(keys, np.zeros(2, bool), old, (0, 1, 2))
    np.testing.assert_array_equal(r["chosen"], [255, 0])
    for k in ("sums", "counts", "high"):
        np.testing.assert_array_equal(r[k][0], r[k][1])
    np.testing.assert_array_equal(r["counts"][2], [2, 1])


def test_never_learn_on_refusals_and_wait_32_after_resumption():
    prior = np.zeros(31, np.uint8)
    chosen = np.repeat([0, 255, 0], [2, 40, 32]).astype(np.uint8)
    actual = C.writes(prior, chosen, 4)
    np.testing.assert_array_equal(np.flatnonzero(actual != 4), [0, 1, 73])
    assert actual.dtype == np.uint8


def test_diagnostic_counts_all_completed_windows_without_wrapping():
    labels = np.repeat([0, 1, 2], 41).astype(np.uint8)
    accepted = np.ones(len(labels)-31, bool)
    accepted[[0, 41, 42, 40, 81]] = False
    result = C.diagnostic_counts(labels, accepted)
    assert result["D"] == dict(total=10, accepted=9, pct=90., passed=True)
    assert result["Discs"]["accepted"] == 8 and not result["Discs"]["passed"]
    assert result["A"]["accepted"] == 10


def test_fourth_slot_clock_moves_but_idle_state_stays_frozen(tmp_path):
    ids = np.array([2, 6])
    initial = np.zeros((4, 2), np.float32), np.zeros((4, 2, 2), np.float32), np.array([2, 6, 7, 3])
    written = np.array([4, 3, 4], np.uint8)

    def save(t, v):
        clocks = initial[2]+np.array([0, 0, 0, int(t == 3)])
        np.savez(tmp_path/f"{t}.npz", values=v, moments=initial[1], steps=clocks, indices=ids)
    for t in (0, 1, 3):
        save(t, initial[0])
    args = tmp_path, ids, initial, written, (0, 1, 3)
    np.testing.assert_array_equal(C.checkpoints(*args)[3][2], [2, 6, 7, 4])
    changed = initial[0].copy()
    changed[1, 0] = .1
    save(3, changed)
    with pytest.raises(AssertionError):
        C.checkpoints(*args)


def test_separate_retention_learning_and_selectivity():
    def row(hit):
        pct = dict(A=85, D=87, joint=80, Discs=50, poison=60)
        return dict(Key=dict(pct=pct, ball=dict(n=100, hits=hit), paddle=dict(n=100, hits=30)),
                    Copy=dict(ball=dict(n=100, hits=1), paddle=dict(n=100, hits=20)),
                    Second=dict(pct=dict(D=87)))
    known = {w: dict(passed=True) for w in ("A", "D", "Discs")}
    rows = {"0": row(2), "24000": row(4), "48000": row(4)}
    args = rows, known, (0, 24000, 48000)
    assert C.decisions(*args)["advance"]
    rows["48000"] = row(3)
    result = C.decisions(*args)
    assert result["retained"] and not result["learned"] and result["selective"]
    known["Discs"]["passed"] = False
    rows["48000"] = row(5)
    assert not C.decisions(*args)["advance"]
