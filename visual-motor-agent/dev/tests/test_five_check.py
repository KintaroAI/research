"""Independent checks for routing, clocks, source identity and pre-return losses."""
import hashlib

import numpy as np
import pytest

import five_check as C
import five_train as T


def test_prescribed_stream():
    bounds, ticks, plan = C.schedule(C.VISITS)
    assert (C.ARMS, C.VISITS, ticks, plan) == (T.ARMS, T.VISITS, T.SAVES, T.PLAN)
    assert bounds == (0, 24000, 48000, 72000, 84000, 96000)
    assert len(plan) == len(set(plan)) == 192 and len(ticks) == 24
    assert all(t+500 in ticks for t in bounds[:-1])
    assert plan[48] == ("D", 0) and plan[96] == ("Discs", 960)
    alternate = (C.VISITS[1], C.VISITS[0], *C.VISITS[2:])
    _, _, swapped = C.schedule(alternate)
    assert swapped != plan and set(swapped) == set(plan)


def test_lowest_index_ties_and_strict_fraction():
    costs = np.full((4, 5, 2), 2., np.float32)
    costs[0, 4] = 0.
    costs[1, 0, 0] = 1.
    costs[2, 0, 0] = .99
    np.testing.assert_array_equal(C.decisions("Greedy", costs), [4, 0, 0, 0])
    np.testing.assert_array_equal(C.decisions("Quarter", costs), [4, 4, 0, 0])
    costs[0, 2, 0] = np.nan
    with pytest.raises(ValueError):
        C.decisions("Quarter", costs)


def test_matches_training_rule_on_changing_winners():
    costs = np.random.default_rng(382).random((192, 5, 2), dtype=np.float32)
    for name, margin in T.MARGINS.items():
        choices = []
        for error in costs:
            choices.append(T.choose(error, choices[-1] if choices else None, margin))
        np.testing.assert_array_equal(C.decisions(name, costs), np.array(choices, np.uint8), strict=True)


def test_changed_idle_moments_are_detected():
    value = np.arange(9, dtype=np.float32)
    moments = np.ones((2, 9), np.float32)
    before = C.digest(value, moments)
    assert before.tobytes() == hashlib.sha256(np.vstack((value, moments))).digest()
    moments[1, -1] += .0001
    after = C.digest(value, moments)
    rows = np.tile(before, (3, 5, 1))
    rows[1:, 0], rows[2, 4] = after, after
    ids = np.array([0, 4], np.uint8)
    C.check_idle(rows, ids)
    rows[2, 1] = after
    with pytest.raises(AssertionError):
        C.check_idle(rows, ids)


def test_common_prefix_includes_the_offer_at_divergence():
    left = (np.zeros(3, np.uint8), np.ones(3), np.ones(3), np.ones(4))
    right = tuple(x.copy() for x in left)
    right[0][1] = 2
    right[2][1] = 1.1
    right[3][2] = 0.
    assert C.shared_prefix((left, right)) == 1
    right[1][1] = 1.2
    with pytest.raises(AssertionError):
        C.shared_prefix((left, right))


def test_specialization_requires_separate_predictors():
    truth = {k:(np.full((7, 128, 16), i),) for i, k in enumerate(("A", "D"))}
    answers = {k:[(truth[k][0].reshape(896, 16),)]*5 for k in truth}
    rows = {k:dict(pct=dict(A=80*(i == 2), D=80*(i == 1), Discs=45*(i == 2)))
            for i, k in enumerate(C.NAMES)}
    result = C.distinct(answers, truth, rows)
    assert result == dict(pairs=[[2, 1]], food=[2], all_three=False)
    rows["Fifth"]["pct"]["Discs"] = 45.
    assert C.distinct(answers, truth, rows)["all_three"]
    answers["D"][1] = (np.zeros((896, 16)),)
    assert not C.distinct(answers, truth, rows)["pairs"]


def test_return_does_not_erase_an_earlier_failure():
    visits = (("A", 0, 1), ("D", 0, 2))
    bounds, ticks, _ = C.schedule(visits)
    rows = {str(t):dict(Auto=dict(pct=dict(A=80, D=80, Discs=45, joint=60))) for t in ticks}
    rows["0"]["Auto"]["pct"]["joint"] = 10
    rows["1000"]["Auto"]["pct"]["A"] = 79
    fixed = {str(t):dict(all_three=True) for t in ticks}
    report = C.report(rows, fixed, np.array([0, 1, 1]), visits, bounds, ticks, 500)
    assert report["old_failures"] == [1000] == report["late_failures"]
    assert report["first_pass"] == 500 and report["switches"] == 1
    assert [r["switches"] for r in report["visits"]] == [0, 0]
