"""Tests for continuous demonstrations, exact handoff and long-run clocks."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cursor_train import LR, windows
import cursor_world as cursor
import cursorblock_train
from cursorpractice_train import placements, render
from cursorstretch import AUDIT, DEMO_AUDIT, DEMOS, END, PLAY, READOUT, START
from cursorstretch_examples import SEED, batch
from cursorstretch_train import save, source
import shared_vision
import square_world as squares


def test_render_slices_do_not_reset_a_partly_finished_game():
    rows = cursor.demonstrations(131, SEED)
    blocks = placements(rows)
    lights = squares.lights(len(rows), squares.LIGHT_SEED)
    clips, ids = render(rows, blocks, windows(rows), lights)
    cuts = [0, 1, 8, 17, 69, 106, 130, 131]
    assert any(rows[i, 3] == 0 for i in cuts[:-1])
    for a, b in zip(cuts, cuts[1:]):
        images, positions = batch(rows, blocks, lights, a, b)
        expected = clips[ids[a:b]].reshape(b-a, 32, 64, 64)
        np.testing.assert_array_equal(images[positions], expected, strict=True)


def dummy(age, count):
    opt = SimpleNamespace(weights=torch.arange(4, dtype=torch.float32), mask=torch.ones(4, dtype=torch.bool),
                          steps=torch.full((4,), age), m=torch.ones(4), v=torch.full((4,), 2.))
    return SimpleNamespace(opt=opt, count=count, teacher=None)


def test_extension_records_absolute_age_and_rejects_bad_clock(tmp_path):
    for key in ("optimizer", "weights", "teacher"):
        (tmp_path/key).mkdir()
    m = dummy(END, END-START)
    m.opt.steps[1] -= 1
    with pytest.raises(ValueError):
        save(tmp_path, m, END)
    m.opt.steps[1] += 1
    save(tmp_path, m, END)
    info = dict(arm="Ramp", number=432, clock=END, lr=LR, vision=shared_vision.SHA256)
    (tmp_path/"info.json").write_text(json.dumps(info))
    teacher = np.full(4, .125, dtype=np.float32)
    np.save(tmp_path/f"teacher/{END}.npy", teacher)
    state, ref, _ = source(tmp_path, "Ramp", END)
    assert state["steps"] == 500000
    for key in ("weights", "m", "v"):
        np.testing.assert_array_equal(state[key], getattr(m.opt, key).numpy(), strict=True)
    np.testing.assert_array_equal(ref, teacher, strict=True)
    with pytest.raises(ValueError):
        source(tmp_path, "Reward", END)
    np.save(tmp_path/f"weights/{END}.npy", teacher)
    with pytest.raises(AssertionError):
        source(tmp_path, "Ramp", END)


def test_full_life_and_checkpoints(tmp_path):
    assert DEMOS[0] == START and DEMOS[-1] == PLAY[-1] == END
    assert set(READOUT) <= set(PLAY) and set((START, END)) <= set(DEMO_AUDIT)
    (tmp_path/"optimizer").mkdir()
    (tmp_path/"weights").mkdir()
    m = dummy(2*END, END)
    cursorblock_train.snapshot(tmp_path, m, END, start=END, ticks=PLAY, audit=AUDIT)
    with np.load(tmp_path/f"optimizer/{END}.npz", allow_pickle=False) as state:
        assert state["steps"] == 1000000
    assert json.loads((tmp_path/f"state_{END}.json").read_text())["tick"] == END
