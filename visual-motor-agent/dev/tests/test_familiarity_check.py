"""Task 00314. Test the frozen baseline, flag thresholds and priority rules."""
import numpy as np
import pytest
import torch

import familiarity_check as C


def test_probe_supplies_only_four_clips_and_repeats_last_twice(monkeypatch):
    class Predictor:
        def ahead_block(self, x):
            np.testing.assert_array_equal(x.flatten(), [0., .25, .5, 1.])
            return torch.tensor([-.5, -.75]).view(1, 2, 1, 1, 1)

    class Model:
        predictor = Predictor()

        def codes(self, frames):
            return torch.tensor([0., .25, .5, 1., .5, .25]).view(1, 6, 1, 1, 1)

        def paint(self, x):
            return x.squeeze(-1).repeat_interleave(4, dim=1)

    monkeypatch.setattr(C.S, "lag", lambda z: z)
    frames = torch.zeros((1, 24, 1, 1), dtype=torch.uint8)
    frames[:, 16:20] = 255
    _, scores = C.probe(Model(), frames)
    np.testing.assert_array_equal(scores[0], [[0., .15625], [.40625, .5]])


def test_repeat_tie_is_unfamiliar_and_absolute_boundary_is_strict():
    errors = np.array([[[.1, .025], [.1, .025]], [[.11, .03], [.1, .05]]], np.float32)
    np.testing.assert_array_equal(C.marks(errors, "Visual"), [False, False])
    np.testing.assert_array_equal(C.marks(errors, "Relative"), [True, False])
    np.testing.assert_array_equal(C.marks(errors, "Absolute"), [False, True])
    errors[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        C.marks(errors, "Visual")


def test_familiar_tie_incompatible_previous_and_spare_slot_take_priority():
    totals = np.diag([2., 1., 0.])
    counts = np.array([2, 1, 0])
    rare = np.array([1, 1, 0])
    x = np.array([.7, .71, 0.])
    x /= np.linalg.norm(x)
    assert C.choose(x, False, totals, counts, rare, 1) == 0
    assert C.choose(x, True, totals, counts, rare, 0) == 1
    assert C.choose(np.array([.5, np.sqrt(.75), 0.]), False, totals, counts, rare, 1) == 0
    assert C.choose(np.array([.49, np.sqrt(1-.49**2), 0.]), False, totals, counts, rare, 0) == 2
    rare[:] = 0
    assert C.choose(x, True, totals, counts, rare, 1) == 2
    assert C.choose(x, False, totals, counts, rare, 0) == 0


def test_full_fallback_and_deployment_without_previous_or_allocation():
    x = np.array([.7, .71, 0.])
    x /= np.linalg.norm(x)
    totals, counts, rare = np.eye(3), np.ones(3, int), np.zeros(3, int)
    assert C.choose(x, True, totals, counts, rare, 0) == 0
    paths = C.read(x[None], np.array([True]), [(totals, counts, rare)])
    np.testing.assert_array_equal(paths, [[1]])
    counts[-1] = 0
    totals[-1] = 0
    a = C.read(np.array([[-.1, -.2, .99], [1., 1., 1.]]), np.array([True, False]),
               [(totals, counts, rare)])
    np.testing.assert_array_equal(a, [[0, 0]])
    np.testing.assert_array_equal(counts, [1, 1, 0])


def test_episode_decisions_are_causal_and_snapshots_not_mutated():
    keys = np.eye(3)[[0, 0, 0, 1, 2, 0]]
    flags = np.array([0, 1, 0, 0, 0, 1], bool)
    chosen, states = C.replay(keys, flags, {1, 3, 6})
    prefix, earlier = C.replay(keys[:3], flags[:3], {1, 3})
    np.testing.assert_array_equal(chosen, [0, 1, 0, 2, 2, 1])
    np.testing.assert_array_equal(chosen[:3], prefix)
    for before, after in zip(earlier, states[:2], strict=True):
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(states[0][1], [1, 0, 0])
    np.testing.assert_array_equal(states[-1][2], [0, 2, 0])


def test_only_relative_can_advance_and_must_beat_visual():
    def passes(v, r, a):
        return C.decision(dict(Visual=v, Relative=r, Absolute=a))[1]

    assert passes(11, 12, 0)
    assert not passes(12, 12, 12)
    assert not passes(0, 11, 12)
