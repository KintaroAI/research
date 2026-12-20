"""Task 00220. Check calibration, persistence, early stops and withdrawal."""
import numpy as np
import pytest

import spare_plan as P
from spare import decisions


def test_thresholds_are_from_the_winning_side():
    errors = np.array([[3, 3]]*19000 + [[5, 6]]*1000 + [[300, 99]]*19001 + [[600, 400]]*999, np.int64)
    assert P.thresholds(errors) == [3, 99]
    with pytest.raises(ValueError):
        P.thresholds(errors[:-1])
    with pytest.raises(ValueError):
        P.thresholds(errors * 0)


def sequence(signal, natural=None):
    rule = P.Novelty()
    raw = np.arange(8, dtype=np.int8) % 3
    actions, starts = [], []
    for i, surprise in enumerate(signal):
        original = raw.copy()
        if natural is not None and i in natural:
            original[0] = 2
        choice, act, opening = rule.choose(original, surprise)
        if opening:
            starts.append(i)
        assert choice[0] == (2 if act == 1 else original[0])
        np.testing.assert_array_equal(choice[1:], original[1:])
        actions.append(act)
    return actions, starts


def test_history_budget_and_spacing():
    a, starts = sequence([True]*1100)
    assert starts == [63, 563, 1063]
    assert sum(a) == 237 and a[162:164] == [1, 0]
    assert sequence([False]*17+[True]*47)[1] == []
    assert sequence([False]*16+[True]*48)[1] == [63]
    assert sequence([True]*63+[False])[1] == []


def test_an_opportunity_stops_and_counts_against_cooldown():
    a, starts = sequence([True]*66+[False]+[True]*500, {66, 563})
    assert starts == [63, 563] and a[63:68] == [1, 1, 1, 3, 0] and a[563:] == [2, 0, 0, 0]
    a, starts = sequence([True]*70, {65})
    assert starts == [63] and a[63:] == [1, 1, 2, 0, 0, 0, 0]


def test_only_novel_can_change_choices_and_only_before_withdrawal():
    policy = P.Novelty()
    raw = np.zeros(8, np.int8)
    label = np.ones(8, np.int8)
    for i in range(64):
        selected, act, opening = decisions("Novel", None, policy, raw, np.array([[6, 7, 10]]),
                                           [5, 6], P.WITHDRAW-63+i)
        assert (selected[0], act, opening) == ((2, 1, True) if i == 63 else (0, 0, False))
    assert decisions("Novel", None, policy, raw, None, None, P.WITHDRAW+1)[0] is raw
    assert decisions("Known", label, None, None, None, None, P.INTRO)[0] is label
    assert decisions("Plain", None, None, raw, None, None, P.INTRO)[0] is raw
