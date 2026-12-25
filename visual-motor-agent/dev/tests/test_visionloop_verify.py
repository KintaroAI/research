"""Task 00453. Verify pixel recurrences separately from content retention."""
import numpy as np
import pytest

import visionloop_verify as audit


def trace():
    t = {k: np.zeros((3, 2), np.int32) for k in audit.DISTANCES}
    t.update({k: np.zeros((3, 2), bool) for k in audit.FLAGS})
    t.update({k: np.zeros((3, 2), np.uint8) for k in audit.COUNTS})
    source = np.zeros((2, 4, 64, 64), np.uint8)
    t["pixel_error"][:, 1] = [1, 0, 1]
    t["change"][:, 1] = 1
    t["two_cycle"][1:, 1] = True
    return t, source, source, np.array([False, True])


def test_fixed_and_oscillating_pixels():
    t, target, source, lit = trace()
    audit.check_trace(t, target, source, lit)
    t["two_cycle"][2, 1] = False
    with pytest.raises(ValueError, match="Left a two-cycle"):
        audit.check_trace(t, target, source, lit)
    t["two_cycle"][2, 1] = True
    t["change"][2, 0] = t["pixel_error"][2, 0] = 1
    with pytest.raises(ValueError, match="Left a fixed"):
        audit.check_trace(t, target, source, lit)


def test_wrong_unsaved_change_and_wrong_cohort():
    t, target, source, lit = trace()
    t["change"][1, 1] = 0
    with pytest.raises(ValueError, match="pixel transition"):
        audit.check_trace(t, target, source, lit)
    t["command_correct"][2, 0] = True
    with pytest.raises(ValueError, match="command cohort"):
        audit.check_trace(t, target, source, lit)


def test_pixel_change_and_cycle_require_exact_frame_equality():
    t, target, _, _ = trace()
    prev = target.copy()
    prev[1, 0, 0, 0] = 1
    audit.transition(target, prev, target, t["change"][1], t["board_change"][1], t["two_cycle"][1])
    older = target.copy()
    older[1, 3, 63, 63] = 1
    with pytest.raises(ValueError, match="period two"):
        audit.transition(target, prev, older, t["change"][1], t["board_change"][1], t["two_cycle"][1])


def test_history_distinguishes_recovery_and_uninterrupted():
    good = np.array([[1, 1, 0, 1], [1, 0, 0, 1], [1, 1, 1, 0]], bool)
    assert audit.history(good) == dict(initial=3, retained=2, endpoint=3, lost=1, gained=1, ever_lost=2,
                                       ever_wrong=3, recovered=2, uninterrupted=1, first_error=1,
                                       worst_pass=2, worst_correct=2)


def test_stability_uses_only_initially_correct_and_separate_unlit_denominator():
    lit = np.arange(200) < 100
    board = np.ones((2, 200), bool)
    cmd = board.copy()
    good = dict(board=board, command=cmd)
    cmd[-1, [0, 100]] = False
    assert audit.decision(good, lit)["stable"]
    cmd[0, 1] = False
    assert not audit.decision(good, lit)["commands"]
    cmd[-1, 101] = False
    assert not audit.decision(good, lit)["unlit"]
