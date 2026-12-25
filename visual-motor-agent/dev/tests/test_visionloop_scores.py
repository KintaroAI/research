"""Synthetic traces with repair, temporary object loss and exact pixel repeats."""
import numpy as np
import pytest

import boardvision_scores as vision
import cursorblock_world
import square_world
import visionloop_scores as scores


def examples():
    starts = np.array([[0, 2, -1], [2, 4, 3], [12, 12, 18]], np.int16)
    groups = np.array(["empty", "blocked", "overlap"], "S8")
    actions = np.array([b"?", b"R", b"?"], "S1")
    x = np.empty((3, 4, 64, 64), np.uint8)
    for i, (c, g, b) in enumerate(starts):
        x[i] = square_world.draw(c, g) if b < 0 else cursorblock_world.draw(c, g, b)
    x[1, :, 4:10, 38:46] = 225
    return x, starts, actions, groups


def fixture():
    data = examples()
    target, starts, actions, _ = data
    first = target.copy()
    first[0, 0, 0, 0] += 1
    second = first.copy()
    second[1, 0, 17:24, 33:40] = 37  # Drop obstacle on just one frame.
    second[2, :, 4:12, 8:16] = 180
    last = first.copy()
    last[2, 0, 17, 9] += 5
    passes = [target, first, second, last]
    trace = {k: [] for k in scores.COUNTS+scores.FLAGS+scores.SUMS}
    for i in range(1, 4):
        frame = passes[i]
        read = vision.measure(frame, target, starts, actions)
        delta = np.abs(frame-passes[i-1].astype(np.int16))
        read["change"] = delta.sum((1, 2, 3))
        read["board_change"] = delta[..., 16:, 8:56].sum((1, 2, 3))
        read["two_cycle"] = (frame == passes[i-2]).all((1, 2, 3)) & (read["change"] > 0) & (i > 1)
        for k in trace:
            trace[k].append(read[k])
    return data, passes, {k: np.asarray(v, np.uint8 if k in scores.COUNTS else
                         bool if k in scores.FLAGS else np.int32) for k, v in trace.items()}


def test_distinguish_initial_error_recovery_and_temporary_loss():
    a = np.array([[0, 1, 1, 1], [1, 0, 0, 1], [1, 1, 0, 1]], bool)
    assert scores.history(a) == dict(initial=3, endpoint=3, uninterrupted=1, ever_wrong=3,
                                     retained=2, lost=1, gained=1, recovered=2, ever_lost=2,
                                     first_error=1, worst_pass=2, worst_correct=2)


def test_prefix_final_drift_fixed_point_and_period_two():
    data, passes, trace = fixture()
    lit = data[2] != b"?"
    scores.validate(trace, lit, steps=3)
    truth = scores.cohorts(trace, lit)
    for k in (1, 2, 3):
        row = scores.checkpoint(passes[k], passes[1], *data, trace, truth, k)
        for key, value in vision.score(passes[k], *data).items():
            if key != "groups":
                assert row[key] == value
        if k == 1:
            assert row["history"]["board"]["first_error"] is None
            assert row["same_first"] == 3 and row["pixel_mae"] > 0
        if k == 2:
            assert row["groups"]["blocked"]["exact_frames"] == 3
            assert row["by_light"]["unlit"]["false_positive"] == 1
            assert not scores.decision(row)["stable"]
    assert row["history"]["board"]["recovered"] == 1
    assert row["history"]["joint"]["uninterrupted"] == 1
    assert row["fixed"] == row["two_cycle"] == row["board_fixed"] == 1
    assert row["history"]["pixels"]["endpoint"] == 1
    assert row["same_first"] == row["board_same_first"] == 2
    assert row["drift_mae"] == 5/(3*4*64*64) and row["board_drift_mae"] == 5/(3*4*48*48)
    assert row["change_mae"] > row["drift_mae"]
    assert scores.decision(row)["stable"]


def test_dim_brightest_command_scored_separately():
    data, _, t = fixture()
    t["lit_below_threshold"][2, 1] = True
    h = scores.cohorts(t, data[2] != b"?")
    assert h["joint"][2, 1] and not h["joint_strict"][2, 1]


def test_cycle_cannot_be_fixed_at_the_same_time():
    data, _, t = fixture()
    t["two_cycle"][2, 0] = True
    with pytest.raises(ValueError, match="period two"):
        scores.validate(t, data[2] != b"?", steps=3)


def test_history_trace_and_snapshot_must_agree():
    data, passes, t = fixture()
    t["cursor_frames"][2, 0] = 0
    with pytest.raises(ValueError, match="cursor_frames"):
        scores.checkpoint(passes[3], passes[1], *data, t, scores.cohorts(t, data[2] != b"?"), 3)


def test_relative_retention_threshold_and_unlit_boundary():
    board = dict(initial=100, retained=99)
    command = dict(initial=99, retained=98)
    row = dict(history=dict(board=board), by_light=dict(lit=dict(history=dict(command=command))),
               unlit=100, false_positive=1)
    assert scores.decision(row) == dict(stable=False, boards=True, commands=False, unlit=True)
    command["retained"] = 99
    assert scores.decision(row)["stable"]
