"""Balanced visual cues and command identity checks on small synthetic boards."""
import numpy as np
import pytest
import torch

import navequal as exp


STATES = np.array([[2, 20, 0], [8, 8, 1 << 23], [32, 9, (1 << 35) | (1 << 4)]])


def test_only_indicator_pixels_change_across_matched_boards():
    pairs = exp.paired_images(STATES)
    expected = np.stack([exp.base.game.frame(s) for s in STATES])
    for i, columns in enumerate(((8, 18), (28, 38))):
        images = expected.copy()
        for x in columns:
            images[:, 4:12, x:x+8] = 225
        np.testing.assert_array_equal(pairs[:, i], images)
    levels = exp.contexts(STATES)
    torch.testing.assert_close(levels, torch.tensor([[225, 225, 48, 48, 48],
                                                     [48, 48, 225, 225, 48]])/255.)
    np.testing.assert_array_equal(pairs[:, 0].sum((1, 2)), pairs[:, 1].sum((1, 2)))


def test_contexts_can_distinguish_position_but_uniform_weights_cannot():
    levels = exp.contexts(STATES)
    weight = torch.zeros(5, 4, 4)
    weight[2:4, 2, 3] = 1.
    assert exp.trial.scores(weight, levels).argmax(-1)[:, 2].tolist() == [2, 3]
    weight[:, 2, 3] = 1.
    assert exp.trial.scores(weight, levels).argmax(-1)[:, 2].tolist() == [3, 3]


def test_old_unbalanced_input_and_duplicated_patterns_rejected(monkeypatch):
    for broken in (exp.base.game.frame, exp.prior.marked):
        monkeypatch.setattr(exp, 'original', broken)
        with pytest.raises(ValueError):
            exp.paired_images(STATES)
