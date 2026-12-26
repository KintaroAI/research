"""Isolated state copies, branch-only gradients and one update per decision."""
import hashlib

import numpy as np
import torch

from boardqueries import Queries, board_error, query_step, simulate
import livemaze as live
from mazementor import Student


class Vision:
    def codes(self, frames):
        return frames.float().reshape(len(frames), -1, 4, 64, 64).mean(2, keepdim=True)/255.

    def paint(self, codes):
        return codes.repeat_interleave(4, dim=1).squeeze(2)


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def ahead_block(self, history):
        return self.w.expand_as(history[:, -2:])


def test_one_shared_update_with_known_gradient():
    # The real history, real outcome and teacher agree at zero, leaving just the extra error.
    model = Student(Vision(), Net(), torch.zeros(1))
    clip = np.zeros((33, 64, 64), np.uint8)
    valid = np.ones((2, 8), bool)
    result = np.full((64, 64), 255, np.uint8)
    terms, image, loss, history = query_step(model, clip, valid, clip[-1], result)
    assert not terms.any() and loss == 1 and not image.any()
    assert model.count == model.opt.steps.item() == 1
    torch.testing.assert_close(model.opt.m, torch.tensor([-.2*4/22]))
    assert model.opt.weights.item() > 0
    torch.testing.assert_close(model.teacher.weights, model.opt.weights*.0001, rtol=1.e-6, atol=0)
    assert history == hashlib.sha256(clip[-24:]).hexdigest().encode()


def test_command_strip_ignored():
    pred = torch.zeros((64, 64), requires_grad=True)
    target = torch.full((64, 64), 255, dtype=torch.uint8)
    loss = board_error(pred, target)
    loss.backward()
    assert loss.item() == 1 and not pred.grad[:16].any() and (pred.grad[16:] < 0).all()


def test_copy_at_goal_does_not_advance_or_mutate_original():
    state = np.array([0, 0, 2])
    lamp = np.full((8, 8), 255, np.uint8)
    blocked, _, _ = simulate(state, 3, lamp)
    moved, command, target = simulate(state, 1, lamp)
    assert blocked == (0, 0, 2) and moved == (6, 0, 2)
    np.testing.assert_array_equal(state, [0, 0, 2])
    np.testing.assert_array_equal(command, live.maze.frame(state, 1, lamp))
    np.testing.assert_array_equal(target, live.maze.frame(moved, 1, lamp))


def test_observer_cannot_replace_live_frames_or_change_greedy_play():
    n = 36
    plan = live.schedule(set(), 8)
    image = live.maze.frame(plan['starts'][0], 0, plan['lights'][0, 0])
    before = live.play(plan, lambda _: image, count=n)
    events = []

    def observe(tick, state, light):
        events.append(tick)
        light.fill(0)
        simulate(state, 1, light)

    after = live.play(plan, lambda _: image, count=n, observe=observe)
    assert events == list(range(1, n+1))
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_copy_uses_exactly_last_23_frames_and_alternate_command():
    frames = np.broadcast_to(np.arange(33, dtype=np.uint8)[:, None, None], (33, 64, 64)).copy()
    old = frames.copy()
    direction = np.array([-1, 3], np.int8)
    q = Queries(direction)
    model = Student(Vision(), Net(), torch.zeros(1))
    for i in (1, 2):
        q.observe(i, (7, 10, 2), np.full((8, 8), 177, np.uint8))
        q.step(model, i, frames, np.ones((2, 8), bool))
    assert model.count == model.opt.steps.item() == 2 and q.index == 1
    copied = old[9:].copy()
    copied[-1] = q.command[0]
    assert q.input_sha256[0] == hashlib.sha256(copied).hexdigest().encode()
    np.testing.assert_array_equal(frames, old)
    np.testing.assert_array_equal(model.batch.numpy(), old)
