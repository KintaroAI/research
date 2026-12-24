"""Task 00441. Check temperature timing and distinguish sampling from overrides."""
import numpy as np
import pytest

import cursortemp_scores as score


def test_adaptive_uses_previous_outcome_and_resets_at_new_goal():
    starts = np.arange(10) % 5 == 0
    repeats = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 0], bool)
    levels = score.schedule("Adaptive", starts, repeats)
    np.testing.assert_array_equal(levels, [.01, .03, .05, .05, .04, .01, .01, .03, .02, .01])
    for name, temp in (("Trace", 0.), ("Low", .03), ("Medium", .05)):
        np.testing.assert_array_equal(score.schedule(name, starts, repeats), np.full(10, temp))


def example():
    data = dict(proposed=np.array(list("UULRC"), "S1"), greedy=np.array(list("UDUDC"), "S1"),
                actions=np.array(list("UULLR"), "S1"), repeated=np.ones(5, bool),
                temperature=np.full(5, .03), uniform=np.random.default_rng(44101).random(5))
    flags = dict(starts=np.array([1, 0, 0, 0, 1], bool), after_collision=np.array([0, 1, 1, 1, 0], bool))
    return data, flags


def test_sampling_can_restore_the_raw_proposal_or_pick_a_third_action():
    counts = score.sampling("Low", *example())
    assert counts == dict(adjusted=3, sampled=4, changed=2, restored=2, third_choice=1,
                          after_collision=3, sampled_after=3, repeated_after=2, greedy_repeat_after=1,
                          temperature_counts={"0.00": 0, "0.01": 0, "0.02": 0, "0.03": 5,
                                              "0.04": 0, "0.05": 0}, mean_temperature=.03)


def test_trace_has_no_sampling_even_when_familiarity_changes_the_move():
    data, flags = example()
    for key in ("temperature", "uniform", "greedy"):
        del data[key]
    counts = score.sampling("Trace", data, flags)
    assert counts["adjusted"] == counts["changed"] == 2
    assert counts["sampled"] == counts["sampled_after"] == 0
    assert counts["temperature_counts"]["0.00"] == 5
    assert counts["repeated_after"] == counts["greedy_repeat_after"] == 2


@pytest.mark.parametrize("field", ["uniform", "temperature"])
def test_wrong_draw_or_temperature_rejected(field):
    data, flags = example()
    data[field][0] += .01
    with pytest.raises(AssertionError):
        score.sampling("Low", data, flags)
