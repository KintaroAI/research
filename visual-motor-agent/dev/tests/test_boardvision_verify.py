"""Task 00452. Independent template, spatial score, command and schedule checks."""
import numpy as np
import pytest
import torch

import boardvision_scores as scores
import boardvision_verify as audit


def sample():
    starts, group = audit.layouts()
    rows = np.array([0, 180, 540, 612, 792, 1152])
    starts, group = starts[rows], group[rows]
    target, actions = audit.targets(starts)
    return dict(starts=starts, group=group, actions=actions, target=target)


def test_training_split_excludes_reserved_blocks_and_held_pairs():
    starts, _ = audit.layouts()
    pool = np.array(sorted(audit.eligible(starts[:180, :2])), np.int16)
    assert len(pool) == 36923
    audit.check_pool(pool, starts)
    for i in (0, 180, 540):
        bad = pool.copy()
        bad[0] = starts[i]
        with pytest.raises(ValueError, match="training boards"):
            audit.check_pool(bad, starts)


def test_temporal_repetition_and_command_count():
    d = sample()
    for i in range(3):
        assert (d["target"][i] == d["target"][i, 0]).all()
        changed = d["target"][i] != d["target"][i+3]
        assert (changed.sum((-1, -2)) == 48).all()
    row = audit.recount(d["target"], d["target"], d["starts"], d["actions"])
    assert row["object_pixels"] == (2+3+2)*2*4*49
    assert row["exact_clips"] == 6 and row["command_correct"] == 3
    assert row["edge_mae"] == row["command_mae"] == 0


def test_first_frame_ambiguous_ring_cancels_whole_clip():
    d = sample()
    draw = d["target"].copy()
    # Half a full ring is exactly halfway between a blank and a goal.
    first = audit.cells(draw)[0, 0]
    blank = np.flatnonzero((first == 37).all(axis=(-2, -1)))[0]
    goal = first[d["starts"][0, 1]]
    y, x = np.nonzero(goal == 246)
    row, col = divmod(blank, 6)
    draw[0, 0, 17+8*row+y[:8], 9+8*col+x[:8]] = 246
    result = audit.recount(draw, d["target"], d["starts"], d["actions"])
    assert result["tied_frames"] == 1 and result["exact_frames"] == 23
    assert result["exact_clips"] == 5


def test_wrong_square_and_tied_unlit_false_positive():
    d = sample()
    draw = d["target"].copy()
    draw[0, :, 4:12, 8:26] = 115
    draw[3, :, 4:12, :] = 48
    result = audit.commands(draw, d["target"], d["actions"])
    assert result["command_correct"] == 2 and result["lit_ties"] == 1
    assert result["false_positive"] == result["lit_below_threshold"] == 1
    assert result["command_mae"] == (225-48)*.75/3


def test_metrics_agree_on_corrupted_frames_and_reject_wrong_edge_error():
    d = sample()
    rng = np.random.default_rng(17)
    frames = (d["target"]+rng.normal(0, 45, d["target"].shape)).round().clip(0, 255).astype(np.uint8)
    row = scores.score(frames, d["target"], d["starts"], d["actions"], d["group"])
    audit.check_scores(frames, d, row)
    row["groups"]["overlap"]["edge_mae"] += .1
    with pytest.raises(ValueError, match="overlap edge_mae"):
        audit.check_scores(frames, d, row)


def test_cpu_replay_tolerates_one_gray_level_only():
    class Constant:
        def codes(self, x):
            return torch.zeros(len(x), 1, 64, 4, 4)

        def paint(self, codes):
            return torch.zeros(len(codes), 4, 64, 64)

    outputs = np.broadcast_to(np.array(1, np.uint8), audit.SHAPE)
    assert audit.replay(Constant(), outputs, outputs) == (12, 1., 1.)
    wrong = np.broadcast_to(np.array(2, np.uint8), audit.SHAPE)
    with pytest.raises(ValueError, match="CPU reconstruction"):
        audit.replay(Constant(), outputs, wrong)
