import numpy as np

import auto_mask_eval as M


def test_streak_counts_start_and_absence():
    hits = np.zeros((4, 125), bool)
    hits[0, 0:7] = True
    hits[0, 15:23] = True
    hits[1, 16:24] = True
    hits[2, 117:] = True
    np.testing.assert_array_equal(M.delay(hits, 1), [1, 17, 118, 126])
    np.testing.assert_array_equal(M.delay(hits, 8), [16, 17, 118, 126])


def test_balanced_directions_and_startup():
    e, t = np.indices((2, 4000))
    choice = (e + t // 125) % 2
    choice[:, :31] = -1
    # An error at the 31st new frame is outside the settled window.
    choice[1, 125+30] = 1
    choice[0, 125+31] = 0
    choice[0, 125:125+15] = 0
    court, discs = [M.switch_row(1, d, [choice]) for d in M.A.ROUTES]
    assert court["n"] == discs["n"] == 31
    assert court["settled_correct"] == court["settled_total"] == 31*94
    assert discs["settled_correct"] == discs["settled_total"] - 1
    assert discs["by16"] == 31 and discs["by8"] == 30
    assert court["reversals"] == discs["reversals"] == 1
    totals = M.total_row(1, "work", choice, np.zeros((2, 4000, 2)))
    assert totals["initial_correct"] == totals["initial_total"] == 2 * 94
    assert totals["total"] == 2 * 3969 and totals["correct"] == totals["total"] - 17


def test_individual_thresholds_and_no_averaging():
    row = dict(settled_correct=99, settled_total=100, n=100, by16=95)
    score = dict(n=[100]*3, ball=[.8]*3)
    slots = {(1, "work", "court", 63): {"court": score, "auto": dict(score, ball=[.77]*3)}}
    assert all(M.criteria([row], slots).values())
    slots[2, "work", "court", 63] = {"court": score, "auto": dict(score, ball=[.76]*3)}
    assert not any(M.criteria([row, dict(row, settled_correct=98, by16=94)], slots).values())
