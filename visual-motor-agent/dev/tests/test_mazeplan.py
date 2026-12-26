"""Check causal decisions with deliberately misleading action and outcome images."""
import numpy as np
import pytest

import mazeplan as p
import mazecursor as maze
from square_world import X


def lamp(scores):
    x = np.zeros((1, 64, 64), np.uint8)
    for k, v in enumerate(scores):
        x[:, 4:12, X[k]:X[k]+8] = v
    return x


def setup(c=8, g=12):
    image = maze.frame((c, g, 0))
    return np.tile(image, (1, 24, 1, 1)), np.full((1, 8, 8), 170, np.uint8)


@pytest.mark.parametrize('arm, cell, action, calls', [
    ('greedy', 8, 0, 2), ('veto', 8, 1, 3), ('veto', 2, 0, 2), ('veto', -1, 0, 2)])
def test_one_rejection_only(arm, cell, action, calls):
    history, lights = setup()
    stack = [lamp([182, 165, 165, 0, 0]), setup(cell)[0][:, 0] if cell >= 0
             else np.zeros_like(history[:, 0]), setup()[0][:, 0]]

    def predict(x):
        return stack.pop(0)
    r = p.decide(arm, history, lights, predict)
    assert r['actions'][0] == action
    assert len(stack) == 3-calls
    assert (r['branches'] >= 0).sum() == calls-1


def test_veto_leaves_click_alone():
    h, lights = setup(12)
    stack = [lamp([10, 0, 0, 0, 11]), h[:, 0]]
    assert p.decide('veto', h, lights, lambda _: stack.pop(0))['actions'][0] == 4


def test_target_must_be_visible_before_click():
    policy = lamp([100, 100, 0, 0, 255])
    a = np.arange(5, dtype=np.int8)[None, :, None]
    c = np.array([8, 14, -1, 8, 12], np.int8)[None, :, None]
    g = np.full_like(c, 12)
    assert p.choose(policy, np.array([[8, 12, 0]]), a, c, g)[0] == 1
    c[0, 4, 0] = 3
    assert p.choose(policy, np.array([[12, 12, 0]]), a, c, g)[0] == 4


def test_time_to_click_ignores_the_new_scene():
    a = np.array([[[0, 4, 1, 1], [1, 0, 4, 1], [2, 4, 4, 4], [3, 0, 0, 4], [4, 2, 1, 2]]])
    c = np.array([[[2, -1, -1, -1], [14, 2, 3, 4], [7, 7, 7, 7], [9, 3, 2, 2], [8, 7, 13, 12]]])
    s, g = np.array([[8, 2, 0]]), np.full_like(c, 2)
    won, stalls, unknown = p.signals(s, a, c, g)
    assert won[0].sum(1).tolist() == [1, 1, 0, 1, 0]
    assert not unknown.any() and stalls[0, 2].sum() == 3
    assert p.choose(lamp([0, 255, 255, 255, 255]), s, a, c, g)[0] == 0


def test_dream_follows_raw_boards_and_the_current_lamp():
    h, lights = setup()
    calls = []

    def predict(x):
        calls.append(x.copy())
        y = np.repeat(h[:, -1], 5, 0)
        y[:, 19, 5] = len(calls)
        return y
    path, _, _, _ = p.dream(h, lights, predict, 4)
    assert len(calls) == 7
    np.testing.assert_array_equal(path[0, :, 0], np.arange(5))
    for t, batch in enumerate(calls):
        if t % 2 == 0:
            np.testing.assert_array_equal(p.brightness(batch[:, -1]).max(-1), [64*170]*5)
        if t:
            np.testing.assert_array_equal(batch[:, :-1], calls[t-1][:, 1:])
            assert (batch[:, -1, 19, 5] == (t if t%2 else t-1)).all()


def test_value_replaces_only_the_ranking_with_stable_ties():
    h, lamp_pixels = setup()
    def predict(x):
        return np.repeat(lamp([200, 100, 155, 180, 0]), len(x), 0)
    def critic(*args):
        return np.array([[0, 5, 5, 4, 1]], np.float32)
    plan = p.decide('value', h, lamp_pixels, predict, critic)
    assert plan['actions'][0] == 2
    assert plan['branches'].shape == (1, 5, 4)
