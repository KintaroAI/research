"""Task 00323. Distinguish temporary activation, lasting state and false recovery."""
import numpy as np
import pytest

import probation_check as C


def route(slots, flags, wait=3):
    keys = np.eye(3)[slots]
    return C.provisional(keys, np.arange(len(keys)), np.array(flags, bool), wait)


def test_interrupted_streak_and_trailing_streak_are_both_abandoned():
    path = [0, 1, 1, 0, 1, 1, 1, 2, 2]
    trace, stats = route(path, np.array(path) != 0)
    np.testing.assert_array_equal(trace["chosen"], path)
    np.testing.assert_array_equal(np.flatnonzero(trace["held"]), [1, 2, 4, 5, 7, 8])
    np.testing.assert_array_equal(trace["sums"], np.diag([2., 1., 0.]))
    assert stats == dict(requests=8, held=6, counts=[2, 1, 0], high=[0, 1, 0])
    assert C.commitments(trace, True, 3) == dict(committed=[38, 44, -1], abandoned=4)


def test_flag_change_does_not_break_requests_and_only_opening_mark_counts():
    trace, stats = route([0, 1, 1, 1], [0, 1, 1, 0])
    assert C.commitments(trace, True, 3) == dict(committed=[38, 41, -1], abandoned=0)
    np.testing.assert_array_equal(trace["held"], [False, True, True, False])
    assert stats["high"] == [0, 0, 0] and stats["counts"] == [1, 1, 0]
    trace["held"][2] = False
    trace["request"][2] = False
    with pytest.raises(ValueError):
        C.commitments(trace, True, 3)


def test_active_but_uncommitted_slot_erases_prior_preference():
    x = np.array([.72, .69, 0.])
    x /= np.linalg.norm(x)
    keys = np.vstack((np.eye(3)[[0, 1, 1, 2]], x))
    trace, stats = C.provisional(keys, np.arange(len(keys)), np.zeros(len(keys), bool), 2)
    # The close choice follows temporary slot two. It must not prefer slot one.
    np.testing.assert_array_equal(trace["chosen"], [0, 1, 1, 2, 0])
    assert stats["counts"] == [2, 1, 0]
    assert C.commitments(trace, True, 2)["abandoned"] == 1


def test_control_writes_are_immediately_counted_without_abandonment():
    keys = np.eye(3)[[0, 1, 0]]
    trace, stats = C.P.assign(keys, np.arange(3), np.array([0, 1, 0], bool), 3)
    assert stats["held"] == 1 and sum(stats["counts"]) == 3
    assert C.commitments(trace, False, 3) == dict(committed=[38, -1, -1], abandoned=0)


def test_false_recovery_requires_prompt_hit_and_no_pure_hits_in_nonempty_visit():
    labels = np.repeat([0, 1, 2, 0], [50, 32, 40, 14])
    mapping = [1, 2, 0]
    choices = np.array(mapping)[labels[37:]]
    choices[81-37] = 1  # Only pure example after entry to motion.
    choices[113-37:121-37] = 1  # A has one pure success at its last tick.
    assert C.false_recovery(labels, choices, mapping, [31, 0, 0]) == 1
    assert C.false_recovery(labels, choices, mapping, [-1, 0, 0]) == 0
    assert C.false_recovery(labels, choices, mapping, [32, 0, 0]) == 0
    choices[121-37] = 1
    assert C.false_recovery(labels, choices, mapping, [0, 0, 0]) == 2


def test_provisional_alone_determines_advance():
    rows = [{name: dict(passed=False) for name in C.METHODS} for _ in range(2)]
    for order in rows:
        order["Provisional"]["passed"] = True
    assert C.result(rows)["advance"]
    rows[1]["Provisional"]["passed"] = False
    rows[1]["Wait24"]["passed"] = True
    assert not C.result(rows)["advance"]
