"""Task 00450. Check depth growth, continuity of command histories, and layout sampling."""
import numpy as np
import pytest
import torch

import cursor_world
import cursorgrow_train as train
from cursorgrow_eval import parent_key
from cursorgrow_layouts import starts, route
from cursorpractice_train import placements
from cursorstretch_examples import batch
from deepgrowth import WIDTH, PREFIX, original
import square_world


def test_transfer_keeps_teacher_separate_preserves_ages_and_normalization():
    base = np.arange(WIDTH, dtype=np.float32)
    state = dict(weights=base, m=base+1, v=base+2, steps=np.int64(train.START))
    teacher = base-1
    new = torch.full((WIDTH,), -2.)
    grown = train.expand(state, teacher, new)
    middle = slice(PREFIX, PREFIX+WIDTH)
    for k, v in grown.items():
        old = teacher if k == "teacher" else state[k]
        expected = np.full(WIDTH, train.START, np.int32) if k == "steps" else old
        np.testing.assert_array_equal(original(v).numpy(), expected, strict=True)
        assert (v[middle] == (-2 if k in ("weights", "teacher") else 0)).all()
    grown["weights"][PREFIX] = 11
    assert grown["teacher"][PREFIX] == -2 and new[0] == -2


def test_reject_wrong_age_or_reset_teacher():
    state = dict(steps=0, weights=np.zeros(1))
    with pytest.raises(ValueError, match="age"):
        train.expand(state, np.ones(1), torch.zeros(1))
    state["steps"] = train.START
    with pytest.raises(ValueError, match="separate teacher"):
        train.expand(state, state["weights"], torch.zeros(1))


def test_insertion_rejects_short_vector():
    with pytest.raises(ValueError, match="Bad vector"):
        train.insert(torch.zeros(WIDTH-1), torch.zeros(WIDTH))


def test_continuation_starts_mid_episode_with_full_history():
    n = 75
    teach = cursor_world.demonstrations(n, train.SEED)
    blocks = placements(teach)
    lights = square_world.lights(n, square_world.LIGHT_SEED)
    boundary = np.flatnonzero(teach[:, 3])[2]+2
    assert not teach[boundary, 3]
    full, ids = batch(teach, blocks, lights, 0, n)
    part, at = batch(teach, blocks, lights, boundary, n)
    np.testing.assert_array_equal(part[at], full[ids[boundary:]], strict=True)


def test_teacher_and_student_have_separate_parent_readouts():
    assert parent_key(False, "") == "demos/Ramp/forecasts/500000.npz"
    assert parent_key(True, "block_") == "teachers/Ramp/block_0.npz"


def test_target_start_is_never_counted_twice_at_reset_or_cut():
    rows = starts(np.array([1, 0, 0, 1, 0, 0]), np.array([0, 1, 1, 0, 0, 1]))
    np.testing.assert_array_equal(rows, [True, False, True, True, False, False])
    assert not rows[4:][0]


def test_viewer_uses_exact_horizontal_first_routes():
    for c in range(36):
        for g in range(36):
            assert list(route(c, g)) == [a for a, _ in cursor_world.path(c, g)]
