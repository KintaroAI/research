"""Task 496. Check warm scores, conflicting axes, vertical targets and actual executed routes."""
import numpy as np
import pytest
import torch

import navsecond_verify as audit


def test_conflicts_compare_the_same_button_under_both_rules_including_blocked_attempts():
    states = np.array([[0, 6, 0], [6, 6, 0], [1, 6, 0]])
    # One state has a choice on each axis. The other two each have one blocked pair.
    table = np.array([[0, 1, 0, 2], [0, 1, 1, 1], [2, 2, 0, 2]])
    data = dict(states=states, next=table)
    rows = dict(A=dict(decoded=states, predictions=states[table[:, [1, 0, 2, 3]]]),
                B=dict(decoded=states, predictions=states[table[:, [0, 1, 3, 2]]]))
    score = audit.movement(data, rows)
    assert score['n_v'] == score['both_v'] == 4
    assert score['n_h'] == score['both_h'] == 4
    assert score['n'] == score['both'] == 8
    rows['A']['predictions'][0, 1] = -1
    rows['B']['predictions'][0, 0] = -1
    rows['B']['predictions'][1, 2] = -1  # blocked horizontally under both rules
    score = audit.movement(data, rows)
    assert score['A']['v_conflict'] == score['B']['v_conflict'] == 3
    assert score['B']['h_conflict'] == 4 and score['B']['horizontal'] == 5
    assert score['both'] == 6 and score['both_v'] == 2 and score['both_h'] == 4


def test_nonidentity_warm_start_and_intermediate_matrix_check():
    levels = np.array([[3, 3, -2, -2, -2], [-2, -2, 3, 3, -2]])/8
    weights = np.zeros((3, 5, 4, 4), np.float32)
    weights[:, 2, 2, 3] = weights[:, 2, 3, 2] = 4
    weights[2, 0, 0, 1] = weights[2, 0, 1, 0] = 4
    scores = (np.eye(4)+np.einsum('ml,tlij->tmij', levels, weights)).astype(np.float32)
    start, last = weights[0].copy(), weights[-1].copy()
    maps = audit.matrices(levels, weights, scores, start, last)
    np.testing.assert_array_equal(maps[0], [[0, 1, 2, 3], [0, 1, 3, 2]])
    np.testing.assert_array_equal(maps[-1], audit.CORRECT)
    with pytest.raises(ValueError, match='initialization'):
        audit.matrices(levels, weights, scores, np.zeros_like(start), last)
    scores[1, 0, 0, 0] += .1
    with pytest.raises(AssertionError):
        audit.matrices(levels, weights, scores, start, last)


def test_first_loss_uses_real_vertical_targets_but_continuous_attempted_commands(monkeypatch):
    class Codec:
        def codes(self, x):
            return x[:, :, None, :4, :4].float()

    class Net:
        def layers(self, x):
            # Read the first continuous button channel.
            return x[:, 1:2]

    monkeypatch.setattr(audit.equal, 'cues', lambda s: np.broadcast_to(
        s[:, 0][None, :, None, None], (2, len(s), 64, 64)))
    # Both cells go to 1 on physical Down and 0 otherwise. In A only Up goes to 1.
    data = dict(states=np.array([[0], [1]]), next=np.array([[0, 1, 0, 0]]*2))
    scores = np.zeros((4, 4), np.float32)
    scores[0, 0] = .25
    rng = np.random.default_rng(49201)
    start = rng.integers(2, size=(2000, 192), dtype=np.int64)[0]
    attempts = rng.integers(4, size=(4, 192), dtype=np.int64)
    truth = attempts == 0
    forecast = np.minimum(1, start+.25*np.cumsum(truth, axis=0))
    expected = np.square(forecast-truth).mean()/.5
    assert audit.first_loss(Net(), Codec(), data, scores, .5) == pytest.approx(expected)


def test_start_plans_execute_the_new_a_world_even_with_identity_predictions():
    states = np.array([[0, 6, 0], [6, 6, 0]], np.int64)
    data = dict(starts=states[:1], states=states, next=np.array([[0, 1, 0, 0]]*2), truth=np.array([1, 0]),
                maze=np.zeros(2, np.int64))
    # A vertical Up now moves down and reaches the goal. Ordinary Up would stall.
    rows = dict(plan=np.zeros((2, 4), np.int8), cost=np.full((2, 4), 5., np.float32),
                arrival=np.zeros(2, np.int64), values=np.array([1, 0], np.float32),
                actions=np.array([[0, 4]+[-1]*30], np.int8),
                played=np.array([[0, 1, 1]+[-1]*30], np.int64), hit=np.array([2], np.int64))
    assert audit.plan(data, 'A', rows)['shortest'] == 1
    with pytest.raises(ValueError, match='played'):
        audit.plan(data, 'B', rows)
