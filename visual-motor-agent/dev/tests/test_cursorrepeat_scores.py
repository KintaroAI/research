"""Task 00442. Separate eligible turns from sampled departures in the current attempt."""
import numpy as np
import pytest

from cursorrepeat_scores import context
from cursortemp_scores import sampling, schedule


def fixture():
    # First goal revisits the first square, then moves to a fresh square.
    # Second goal ends with an unchanged board and the third starts there.
    starts = np.array([1, 0, 0, 0, 1, 0, 1], bool)
    boards = np.array([[i, 2, 3] for i in [0, 1, 0, 6, 0, 0, 0, 1]])
    data = dict(before=boards[:-1], after=boards[1:], repeated=np.array([0, 1, 0, 1, 1, 1, 0], bool),
                actions=np.array(list("RLDURCR"), "S1"), greedy=np.array(list("RLRURCR"), "S1"),
                proposed=np.array(list("RLDURCR"), "S1"), temperature=np.array([0, 0, .05, 0, 0, .05, 0]),
                uniform=np.random.default_rng(44101).random(len(starts)))
    return data, dict(starts=starts, after_collision=np.zeros(len(starts), bool))


def test_repeat_uses_last_outcome_within_attempt_and_switches_off_immediately():
    data, flags = fixture()
    np.testing.assert_array_equal(schedule("Repeat", flags["starts"], data["repeated"]),
                                  data["temperature"], strict=True)
    counts = sampling("Repeat", data, flags)
    assert counts["temperature_counts"]["0.05"] == 2
    assert counts["temperature_counts"]["0.00"] == 5
    assert counts["sampled"] == counts["restored"] == 1
    assert counts["changed"] == 0


def test_gate_is_not_allowed_to_change_greedy_when_off():
    data, flags = fixture()
    data["actions"][3] = b"L"
    with pytest.raises(ValueError, match="unsampled turn"):
        sampling("Repeat", data, flags)


@pytest.mark.parametrize("field,index", [("uniform", 1), ("temperature", 4)])
def test_draw_clock_and_repetition_do_not_restart_or_leak_across_boundary(field, index):
    data, flags = fixture()
    data[field][index] = .05
    with pytest.raises(AssertionError):
        sampling("Repeat", data, flags)


def test_context_distinguishes_repeat_from_first_visit_or_new_goal():
    data, flags = fixture()
    data["actions"][0] = b"D"
    assert context(data, flags["starts"]) == dict(after_repeat=2, changed_after_repeat=1,
                                                  changed_other=1, changed_to_new=1)
    del data["greedy"]
    assert context(data, flags["starts"]) == dict(after_repeat=2, changed_after_repeat=0,
                                                  changed_other=0, changed_to_new=0)


def test_context_rebuilds_board_visits_independent_of_logged_repeat_flags():
    data, flags = fixture()
    data["repeated"][-1] = True
    with pytest.raises(AssertionError):
        context(data, flags["starts"])
