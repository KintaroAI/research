"""The 100k fork and every subsequent chunk retain the demonstration history and Adam state."""
from types import SimpleNamespace

import numpy as np
import torch

import cursor_world
from cursor_train import windows
from cursormillion_train import restore, segment
import square_world as game
from square_train import indices, render


def test_segment_keeps_preceding_actions_and_reset_histories():
    stream = windows(cursor_world.demonstrations(100, 42202))
    ids = indices(stream)
    masks = game.lights(len(stream), game.LIGHT_SEED)
    boards = game.boards().reshape(1296, 64, 64)
    full = render(boards, stream[:, 6], masks)
    assert (ids[3:, 0] >= 1296).any() and (ids[3:, 4] < 1296).any()
    for start, end in ((3, 4), (4, 20), (20, 70), (70, 100)):
        clips, rows = segment(boards, stream, ids, masks, start, end)
        np.testing.assert_array_equal(clips.numpy()[rows.numpy()], full[ids[start:end]], strict=True)
    np.testing.assert_array_equal(indices(stream), ids)


def test_resume_copies_parameters_moments_and_clocks():
    state = {name: np.arange(10, dtype=np.float32) + i for i, name in enumerate(("weights", "m", "v"))}
    opt = SimpleNamespace(steps=torch.zeros(10, dtype=torch.int64), mask=torch.zeros(10, dtype=torch.bool),
                          **{name: torch.empty(10) for name in state})
    restore(opt, state)
    assert opt.mask.all() and (opt.steps == 100000).all()
    for name in state:
        actual = getattr(opt, name).numpy()
        assert not np.shares_memory(actual, state[name])
        np.testing.assert_array_equal(actual, state[name], strict=True)
