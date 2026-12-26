"""Active and inactive branches of the short-dream intervention."""
import hashlib

import numpy as np
import torch

import dreamlesson as lesson
import mazecursor as maze
import midream
import square_world as strip


def plans():
    paths = np.zeros((4, 4, 3), np.int64)
    paths[..., 1] = 5
    paths[..., 0] = [[1, 2, 3, 5], [6, 5, 4, 3], [4, 5, 1, 1], [7, 8, 9, 2]]
    return paths


def test_pick_first_shortest_then_filter_post_arrival():
    s = (0, 5, 0)
    p = plans()
    assert lesson.select(s, p) == (1, 2)
    p[1, 3, 0] = -2
    assert lesson.select(s, p) == (2, 2)
    p[2, 0, 2] = 91
    assert lesson.select(s, p) == (0, 4)
    p[0, 2, 1] = 3
    assert lesson.select(s, p) == (-1, 0)


def test_cannot_earn_credit_for_stalls_or_loops():
    p = plans()
    p[0, 2, 0] = 1
    p[1, 0, 0] = 0
    p[2, :, 0] = [1, 1, 5, 3]
    assert lesson.select((0, 5, 0), p) == (-1, 0)


def test_imagination_matches_screening_loop():
    history = np.repeat(maze.frame((0, 5, 0))[None], 24, axis=0)
    lamp = strip.lights(1, 486)[0, 0]
    actions = lesson.schedule()[12002]
    assert np.array_equal(actions[:, 0], np.arange(4))
    def predict(x):
        return np.bitwise_xor(x[:, -1], x[:, -2])
    raw = midream.imagine(dict(history=history[None], lamp=lamp[None], actions=actions), predict)
    digest = hashlib.sha256()
    new = lesson.imagine(history, lamp, actions, predict, digest)
    assert digest.hexdigest() == raw['history_sha256'].item()
    np.testing.assert_array_equal(new, raw['results'])


def test_use_only_command_pixels_with_real_scaling():
    lamp = strip.lights(1, 486)[0, 0]
    frame = maze.frame((3, 5, 0), 3, lamp)
    frame[16:] = 0
    assert lesson.command_error(torch.from_numpy(frame).float()/255, 3, lamp) == 0
    x = torch.zeros((64, 64), requires_grad=True)
    error = lesson.command_error(x, 3, lamp)
    error.backward()
    assert torch.count_nonzero(x.grad) == 320
    assert not x.grad[12:].any()
    expected = (torch.from_numpy(frame[4:12, 38:46]).float()/255).square().sum()+256*(strip.OFF/255)**2
    torch.testing.assert_close(error, expected/4096)


def test_control_step_precommand_eligibility():
    class NoAdvice:
        def pair(self, frames, valid):
            return 1
    logged = lesson.Lessons(lambda x: x[:, -1])
    frames = np.repeat(maze.frame((3, 5, 0))[None], 33, axis=0)
    masks = np.zeros((2, 8), bool)
    for i in range(33):
        logged.observe(i+12001, (3, 5, int(i == 32)), strip.lights(1, 486)[0, 0])
        assert logged.step(NoAdvice(), i+12001, frames, masks) == 1
    assert [d[0] for d in logged.dreams] == list(range(12002, 12030))
    assert not logged.lessons
