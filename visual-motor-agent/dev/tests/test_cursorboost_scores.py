"""Click-relative timing and matched unassisted criteria for task 00439."""
import numpy as np
import pytest

import cursorboost_scores as score


def test_exposure_includes_click_renews_clips_and_does_not_stack():
    hits = np.zeros(11, bool)
    hits[[1, 3, 10]] = True
    wrong = np.zeros_like(hits)
    wrong[[5, 8]] = True
    low, high = 3.e-6, 4.5e-6
    rates = np.array([low]+[high]*6+[low]*3+[high], np.float32)
    observed = score.exposure(hits, wrong, rates)
    assert observed == dict(base=4, boosted=7, triggers=3, renewals=1, following=4,
                            wrong_click=1, fraction=7/11, mean_rate=(4*low+7*high)/11)
    assert score.exposure(hits, wrong, None)["boosted"] == 0
    for invalid in (np.roll(rates, 1), rates.astype(float), np.full_like(rates, low)):
        with pytest.raises(AssertionError):
            score.exposure(hits, wrong, invalid)
    rates[8] = high
    with pytest.raises(AssertionError):
        score.exposure(hits, wrong, rates)


def test_same_total_does_not_imply_same_solutions():
    original = np.array([True, False, False, True])
    changed = np.array([False, False, True, True])
    assert score.matched(original, changed) == dict(gained=1, lost=1, both=1, neither=1,
                                                    gained_ids=[3], lost_ids=[1])
    with pytest.raises(ValueError):
        score.matched(original, changed[:-1])


def test_detours_use_relative_goal_and_wrong_clicks_count_each_attempt():
    starts = score.block.trials()
    mask = np.zeros(360, bool)
    c, g, _ = starts[score.AXIAL].T
    mask[score.AXIAL] = (g % 6) < (c % 6)
    mask[0] = True
    boards = np.repeat(starts[:, None], 4, axis=1)
    actions = np.zeros((360, 3), "S1")
    actions[0] = b"C"
    boards[0, 2, 0] = starts[0, 1]
    obs = dict(starts=starts, boards=boards, actions=actions, hit=mask)
    empty = dict(hit=np.ones((396, 2), int))
    empty["hit"][0, 1] = 0
    row = dict(diagnostic=dict(premature=1), block=dict(hit=37), axial=dict(hit=36),
               held=dict(second=179))
    result = score.outcomes(row, empty, obs)
    assert row["directions"] == dict(U=0, D=0, L=36, R=0)
    assert row["wrong_click"] == 2
    assert not result["empty"][0] and result["empty"][1:].all()
    row["held"]["second"] += 1
    with pytest.raises(ValueError, match="totals"):
        score.outcomes(row, empty, obs)


def test_require_both_checkpoints_keep_assisted_and_frozen_results_separate():
    def arm(hits, goals, block, detours, empty, both):
        scores = {t: dict(block=dict(hit=block), axial=dict(hit=detours),
                          held=dict(second=empty), paired=dict(three=both)) for t in score.LATE}
        return dict(scores={"0": {}, **scores}, live=dict(all=dict(hits=hits, goals=goals)))

    arms = dict(Constant=arm(50, 100, 100, 30, 153, 0), Boost=arm(44, 80, 118, 30, 144, 18))
    result = score.decision(arms)
    assert result["live"] and result["live_gain_pp"] == 5 and result["guarded_inference"]
    assert result["floors"]["Boost"] == dict(retained=True, anticipates=True)
    arms["Boost"]["live"]["all"]["goals"] += 1
    early = arms["Boost"]["scores"]["75000"]
    early["block"]["hit"] -= 1
    early["paired"]["three"] -= 1
    result = score.decision(arms)
    assert not result["live"] and not result["inference"] and result["guards"]
    assert not result["floors"]["Boost"]["anticipates"]
    early["block"]["hit"] += 1
    early["axial"]["hit"] -= 1
    assert not score.decision(arms)["guards"]
    early["axial"]["hit"] += 1
    early["held"]["second"] -= 1
    result = score.decision(arms)
    assert result["inference"] and not result["guarded_inference"]
    assert not result["floors"]["Boost"]["retained"]
    arms["Constant"]["scores"]["0"]["mismatch"] = True
    with pytest.raises(ValueError, match="Unequal"):
        score.decision(arms)
