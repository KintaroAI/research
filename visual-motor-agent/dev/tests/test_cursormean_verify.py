"""Task 00445. Counterexamples for matching a mean and matching a schedule."""
from fractions import Fraction

import numpy as np
import pytest

import cursormean_verify as audit


def info():
    return dict(arm="Mean", number=430, device="NVIDIA GeForce RTX 3090", parent="practice",
                vision=audit.V.shared_vision.SHA256, updates=100000, clock=200000,
                ticks=list(audit.TICKS), seed=43701, light_seed=43702, lr=3.e-6, alpha=.18,
                half_life=4, teacher_rate=1.e-4, length=0, penalty=.571546, hit_penalty=.571546)


def test_three_arms_match_except_for_penalty_and_identifiers():
    row = info()
    audit.settings(row, "Mean", "practice")
    for arm, value in (("Slow", 1.), ("Reward", .1)):
        audit.settings(dict(row, arm=arm, number=429, length=4, penalty=1., hit_penalty=value),
                       arm, "practice")


@pytest.mark.parametrize("key,value", [
    ("teacher_rate", .001), ("penalty", .571545), ("hit_penalty", .1), ("length", 4),
    ("number", 429), ("parent", "elsewhere"), ("seed", 43702), ("clock", 100000),
    ("device", "RTX 4090"), ("lr", 3.e-5), ("temperature", .05)])
def test_reject_setting_mismatch(key, value):
    with pytest.raises(ValueError, match="Wrong settings"):
        audit.settings(dict(info(), **{key: value}), "Mean", "practice")


def stream():
    return dict(penalty=np.full(audit.END, .571546, np.float32),
                teacher_loss=np.zeros((audit.END, 2), np.float32))


def test_mean_alone_does_not_establish_a_constant_penalty():
    data = stream()
    audit.constant(data)
    original = data["penalty"].astype(np.float64).sum()
    data["penalty"][0] -= .125
    data["penalty"][-1] += .125
    assert data["penalty"].astype(np.float64).sum() == original
    with pytest.raises(ValueError, match="Mean penalty"):
        audit.constant(data)


@pytest.mark.parametrize("i,value", [(0, -1.), (1, 1.01), (1, np.nan)])
def test_bad_disagreement(i, value):
    data = stream()
    data["teacher_loss"][2, i] = value
    with pytest.raises(ValueError):
        audit.constant(data)


def test_mean_follows_world_clicks_including_renewal_and_truncation():
    goals = [1, 1, 2, 2, 3, 3, 3, 3, 3, 4]
    actions = np.frombuffer(b"RCRCRRRRC", "S1")
    cursor = [0, 1, 1, 2, 2, 2, 2, 2, 3]
    before = np.column_stack((cursor, goals[:-1], [8]*9))
    after = before.copy()
    after[:, 1] = goals[1:]
    data = dict(before=before, after=after, actions=actions,
                teacher_loss=np.zeros((9, 2), np.float32),
                penalty=np.array([1., .1, .1, .1, .1, .1, .1, 1., .1], np.float32))
    assert audit.average(data) == Fraction(3, 10)
    data["penalty"][[0, 1]] = data["penalty"][[1, 0]]
    with pytest.raises(ValueError, match="Reward penalty"):
        audit.average(data)
