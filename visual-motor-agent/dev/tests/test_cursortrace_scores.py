"""Task 00440. Trace exposure and treatment-minus-reference decisions."""
import numpy as np
import pytest

import cursortrace_scores as score


def example():
    def flag(*index):
        return np.isin(np.arange(20), index)

    # Timeout on turn 12, successes at 17 and 19, one unfinished movement.
    flags = dict(starts=flag(0, 12, 17, 19), hits=flag(16, 18), timeouts=flag(11),
                 cursor_moved=flag(0, 11, 12, 14, 17, 19), goals=flag(11, 16, 18),
                 reversals=flag(11, 14), overrides=flag(12, 13, 17, 19))
    terms = np.zeros((20, 3), np.float32)
    terms[:, 0] = flags["cursor_moved"]
    terms[:, 1] = flags["goals"]
    terms[16, 2] = .5 / (.75**3 + .75)
    terms[18, 2] = .5
    return flags, terms


def test_credit_only_completed_routes_and_count_all_turns_in_age():
    flags, terms = example()
    observed = score.eligibility(flags, terms, .5)
    assert observed == dict(hits=2, timeouts=1, movements=6, successful_movements=3,
                            credited_hits=2, credited_movements=3, credited_overrides=2,
                            credited_reversals=1, mean_lag=pytest.approx(1.86))


def test_mean_has_movements_but_no_credit():
    flags, terms = example()
    with pytest.raises(AssertionError):
        score.eligibility(flags, terms, 0.)
    terms[:, 2] = 0
    counts = score.eligibility(flags, terms, 0.)
    assert counts["successful_movements"] == 3 and counts["credited_movements"] == 0
    assert counts["mean_lag"] is None and counts["credited_hits"] == 0


@pytest.mark.parametrize("turn,column,value", [(11, 1, 0), (13, 0, 1), (17, 2, .5),
                                                (16, 2, .5/(1+.75)), (18, 2, .25)])
def test_reject_incorrect_trace_metadata(turn, column, value):
    flags, terms = example()
    terms[turn, column] = value
    with pytest.raises(AssertionError):
        score.eligibility(flags, terms, .5)


def test_positive_gain_always_favors_test_arm():
    def arm(hits, block, empty, three):
        row = dict(block=dict(hit=block), axial=dict(hit=1), held=dict(second=empty),
                   paired=dict(three=three))
        return dict(scores={"0": {}, "75000": row, "100000": row},
                    live=dict(all=dict(hits=hits, goals=100)))

    for a, b in score.PAIRS:
        arms = {a: arm(50, 120, 144, 18), b: arm(45, 102, 153, 17)}
        result = score.compare(arms, a, b)
        assert result["live_gain_pp"] == 5 and result["live"] and result["guarded_inference"]
        assert result["late"]["100000"] == dict(block=18, detours=0, empty=-9)
        assert result["floors"][a]["anticipates"] and not result["floors"][b]["anticipates"]
