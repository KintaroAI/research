import numpy as np
import pytest

from cursorsoft_margins import describe


def test_mass_counts_all_four_alternatives_and_is_offset_invariant():
    # Each of four alternatives has 1/16 the weight of the winner.
    scores = np.array([[np.log(16), 0., 0., 0., 0.], [1000., 0., 0., 0., 0.]])
    row = describe(scores, [b"U", b"U"], [b"D", b"U"], 1.)
    assert row["probability_sum"] == pytest.approx(.2)
    assert row["at_least_one_percent"] == row["changed_there"] == row["changed"] == 1
    other = describe(scores-50., [b"U", b"U"], [b"U", b"U"], 1.)
    assert other["changed"] == 0
    assert other["probability_sum"] == pytest.approx(.2)


def test_disagreement_with_greedy_is_detected():
    with pytest.raises(AssertionError):
        describe(np.array([[.7, .4, .2, .1, .1]]), [b"D"], [b"U"])
