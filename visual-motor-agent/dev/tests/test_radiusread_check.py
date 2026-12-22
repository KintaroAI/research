"""Task 00349. Boundary cases for a single-read, fixed routing fallback."""
import numpy as np
import pytest

import radiusread_check as C


def test_initial_empty_and_specialist_without_familiar_slot():
    x = np.eye(2)
    args = (x, np.eye(2), np.zeros(2, int), np.zeros(2, int), np.full(2, 255, np.uint8))
    raw, before, after = C.choose(*args)
    assert (raw == 255).all() and not before.any() and not after.any()
    args[2][0] = args[3][0] = 100
    args[4][0] = 2
    raw, before, after = C.choose(*args)
    assert not raw.any() and (before == 2).all() and (after == 2).all()


def test_young_high_majority_threshold_is_inclusive_and_tie_uses_first_key():
    x = np.array([[.5, .5, np.sqrt(.5)], [.49, .49, np.sqrt(1-2*.49**2)]])
    args = (x, np.eye(2, 3)*31, np.array([31, 31]), np.array([16, 15]), np.array([2, 1], np.uint8))
    raw, before, after = C.choose(*args)
    np.testing.assert_array_equal(raw, [0, 0])
    np.testing.assert_array_equal(before, [2, 2])
    np.testing.assert_array_equal(after, [2, 1])


def test_mature_threshold_only_after_32_samples_and_only_for_high_error():
    x = np.array([[.80, .6], [.60, .8], [1., 0.]])
    args = (x, np.eye(2)*32, np.array([32, 32]), np.array([17, 16]), np.array([2, 0], np.uint8))
    copies = [a.copy() for a in args]
    raw, before, after = C.choose(*args)
    np.testing.assert_array_equal(raw, [0, 1, 0])
    np.testing.assert_array_equal(before, [2, 0, 2])
    np.testing.assert_array_equal(after, [0, 0, 2])
    for a, b in zip(args, copies, strict=True):
        np.testing.assert_array_equal(a, b)
    args[2][0] = 31
    np.testing.assert_array_equal(C.choose(*args)[2], before)


def test_change_counts_track_both_better_and_worse_answers_on_a_tie():
    a = np.array([[1, 1], [0, 1], [1, 0], [0, 1], [1, 1]], bool)
    b = np.array([[1, 1], [1, 1], [0, 1], [0, 0], [1, 1]], bool)
    stats = C.compare(np.array([0, 1, 1, 1, 1], bool), a, b)
    assert stats["helpful"] == stats["harmful"] == 1 and stats["indifferent"] == 2
    assert stats["corrected"] == stats["lost"] == 2
    with pytest.raises((AssertionError, ValueError)):
        C.compare(np.zeros(5, bool), a, b)


def test_pair_counts_ignore_positions_with_identical_truth():
    truth = dict(A=np.array([[0, 0, 0]]), D=np.array([[0, 1, 1]]), E=np.array([[2, 2, 2]]))
    left = {"A": (None, np.array([[1, 1, 0]])), "D": (None, truth["D"]), "E": (None, truth["E"]),
            "Discs": (None, np.array([[2, 0]], np.uint8))}
    right = dict(left, A=(None, truth["A"]), Discs=(None, np.array([[0, 2]], np.uint8)))
    original = {w: np.zeros(1, int) for w in C.Y.WORLDS}
    after = dict(original, A=np.ones(1, int), Discs=np.ones(1, int))
    results = C.count_changes([left, right], (original, after), truth)
    assert results["A"]["corrected"] == 2 and results["joint"]["corrected"] == 1
    assert results["joint"]["eligible"] == 2 and results["joint"]["after"] == 2
    assert results["Discs"]["indifferent"] == 1
    assert results["Discs"]["food"]["lost"] == results["Discs"]["poison"]["corrected"] == 2


def test_decision_requires_floors_at_all_late_times_and_average_guardrails():
    baseline = dict(joint=58, D=81, E=81, Discs=46, poison=61)
    changed = {k: v-1 for k, v in baseline.items()}
    changed["joint"] = 60
    rows = {str(t): {m: {"pct": dict(changed if m == "Fallback" else baseline)} for m in C.METHODS}
            for t in range(24000, 48001, 4000)}
    assert C.summarize(rows)["advance"]
    rows["48000"]["Fallback"]["pct"]["poison"] = 59.9
    assert not C.summarize(rows)["advance"]
    rows["48000"]["Fallback"]["pct"].update(poison=62, D=79.9)
    result = C.summarize(rows)
    assert not result["advance"] and result["failed"] == [48000]
