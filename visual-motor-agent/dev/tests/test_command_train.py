"""Continuation, rendering, selection budgets and historical controls."""

import numpy as np
import pytest
import torch

import command_reference as ref
from command_schedule import AUDIT, LONG, PRACTICE, SCHEDULE
import command_train as train
import cursor_train
import cursor_world
from salience import LocalAdam, WIDTH


def test_schedules_join_the_archived_controls_without_gaps():
    prior = set(cursor_train.SAVES)
    supply = prior | set(SCHEDULE[408]["Mixed"]) | set(SCHEDULE[409]["Return"])
    assert supply == set(LONG) and len(LONG) == 27
    assert SCHEDULE[409]["Initial"] == PRACTICE
    assert set(SCHEDULE[409]["Initial"]).issubset(prior)
    assert train.BUDGET == {"Random": WIDTH//10, "Thirty": 3*WIDTH//10}


def test_first_complete_discs_window():
    frames = np.arange(-30, 540)
    def window(n, arm):
        j = train.motion_start(n+100000, arm)
        return frames[j:j+32]
    assert (window(1, "Mixed") <= 0).sum() == 31
    assert (window(1, "Fresh") > 0).all()
    assert np.array_equal(window(1, "Fresh"), window(32, "Mixed"))
    assert window(500, "Mixed")[-1] == 500
    assert window(500, "Fresh")[-1] == 531


def test_teacher_continues_midsequence():
    data = cursor_world.demonstrations(501, 42203)
    np.testing.assert_array_equal(data[:500], cursor_world.demonstrations(500, 42203))
    ids = cursor_train.windows(data)
    assert not data[-1, 3] and data[-2, 0] == data[-2, 1]
    np.testing.assert_array_equal(ids[-1, :6], ids[-2, 2:])


def test_resume_restores_all_dense_state_and_rejects_damage(tmp_path):
    path = tmp_path/"optimizer/100000.npz"
    path.parent.mkdir()
    fields = {name: np.full(3, i+1, np.float32) for i, name in enumerate(["weights", "m", "v"])}
    np.savez(path, steps=np.int32(100000), **fields)
    key = str(path.relative_to(tmp_path))
    entries = {key: cursor_train.digest(path.read_bytes())}
    opt = LocalAdam(torch.zeros(3))
    train.restore(opt, tmp_path, entries, 100000)
    assert opt.steps.tolist() == [100000]*3 and opt.mask.all()
    for k, v in fields.items():
        np.testing.assert_array_equal(getattr(opt, k).numpy(), v)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong parent"):
        train.restore(opt, tmp_path, entries, 100000)


def test_relative_movement_and_physical_adam_saves():
    a = np.array([3., 4.], np.float32)
    assert ref.distance(a, a) == 0.
    assert ref.distance(a, a+[0, 1]) == pytest.approx(20.)
    for n, t in ((408, 100000), (409, 300500), (410, 0)):
        assert min(AUDIT[n]) == t and max(AUDIT[n]) == max(max(s) for s in SCHEDULE[n].values())
