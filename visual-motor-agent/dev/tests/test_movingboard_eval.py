"""Test true time ordering, per-frame labels and compressed CUDA-loop counters on CPU."""
import numpy as np
import pytest
import torch

import cursorhorizon
import movingboard_eval as ev
import movingboard_scores as scores
import square_world


def tile(frame, k):
    y, x = 17+8*(k//6), 9+8*(k % 6)
    return frame[y:y+7, x:x+7]


def patch(frame, k):
    return frame[4:12, 8+10*k:16+10*k]


def fixtures():
    starts = np.full((2, 5, 12), -1, np.int16)
    starts[0, :, :2] = [(0, 2), (1, 2), (2, 2), (2, 14), (8, 14)]
    starts[0, :, 2] = [5, 5, 5, 11, 11]
    starts[1, :, :2] = [(29, 15), (23, 15), (22, 15), (16, 15), (15, 15)]
    actions = np.array([[3, 3, 4, 1], [0, 2, 0, 2]], np.int8)
    off = np.empty((2, 4, 64, 64), np.uint8)
    for i, j in np.ndindex(actions.shape):
        c, g, b = starts[i, j+1, :3]
        off[i, j] = square_world.draw(c, g)
        if b >= 0:
            tile(off[i, j], b)[:] = 122
    lit = off.copy()
    lights = square_world.lights(2, 444)
    for i, j in np.ndindex(actions.shape):
        patch(lit[i, j], int(actions[i, j]))[:] = lights[i, j]
    return dict(starts=starts, actions=actions, counts=np.array([1, 0], np.uint8),
                Speckled_0=lit, Off_0=off)


def reference(data, frames, lit):
    """Direct int64 SSE at every tile, without the fast decoder's matrix identity."""
    book = cursorhorizon.templates().astype(np.int64)
    result = {k: np.zeros(frames.shape[:2], bool) for k in ev.MASKS}
    for i, j in np.ndindex(frames.shape[:2]):
        frame = frames[i, j]
        state = data["starts"][i, j+1]
        objects = [set(), set(), set()]
        tied = False
        for pos in range(36):
            cost = ((book-tile(frame, pos))**2).sum((1, 2))
            tied |= (cost == cost.min()).sum() > 1
            label = int(cost.argmin())
            for k, codes in enumerate(((1, 3), (2, 3), (4,))):
                if label in codes:
                    objects[k].add(pos)
        result["tied"][i, j] = tied
        expected = [{state[0]}, {state[1]}, set(state[2:]) - {-1}]
        for k, name in enumerate(("cursor", "goal", "block")):
            result[name][i, j] = not tied and objects[k] == expected[k]
        result["exact"][i, j] = not tied and objects == expected
        means = [patch(frame, k).mean() for k in range(5)]
        tie = means.count(max(means)) != 1
        result["winner"][i, j] = lit and not tie and means.index(max(means)) == data["actions"][i, j]
        result["command_tie"][i, j] = lit and tie
        result["bright"][i, j] = max(means) >= 114.375
    return result


class Replay:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.seen = []

    def codes(self, x):
        self.seen.append(x.numpy().copy())
        return x

    def paint(self, z):
        return torch.from_numpy(next(self.outputs)).float()/255


@pytest.mark.parametrize("display", ["Off", "Speckled"])
def test_loop_and_reader_vs_independent_reference(display):
    data = fixtures()
    original = data[display+"_0"]
    lit = display == "Speckled"
    altered = original.copy()
    # One missing obstacle, one extra cursor, one ring/blank exact tie.
    tile(altered[0, 2], 11)[:] = 37
    tile(altered[1, 3], 28)[:] = cursorhorizon.templates()[1]
    tile(altered[1, 0], 28)[cursorhorizon.templates()[2] == 246] = [141, 142]*8
    # Only the first frame reaches the threshold, even though 114 looks almost identical.
    for j in range(2):
        patch(altered[0, j], 3)[:] = 114
    patch(altered[0, 0], 3)[:3] = 115
    patch(altered[0, 2], 1)[:] = patch(altered[0, 2], 4)
    random = np.random.default_rng(47).integers(0, 256, original.shape, dtype=np.uint8)
    outputs = [original, altered, original, random]
    model = Replay(outputs)
    saved, trace = ev.repeat(model, data, display, 0, "cpu", saves=(1, 2, 3, 4), capture=False)
    scores.validate(trace, lit, 2, steps=4)
    assert trace["exact"][0].all() and not trace["exact"][1].all()
    assert trace["bright"][1, 0, 0] and not trace["bright"][1, 0, 1]
    assert trace["command_tie"][1, 0, 2] == lit
    assert trace["two_cycle"][2].all()
    for j, raw in enumerate(outputs):
        previous = original if j == 0 else outputs[j-1]
        np.testing.assert_array_equal(previous, model.seen[j])
        np.testing.assert_array_equal(saved[j+1], raw)
        cpu = scores.readout(raw, data["starts"], data["actions"], lit)
        for k, expected in reference(data, raw, lit).items():
            np.testing.assert_array_equal(trace[k][j], expected)
            np.testing.assert_array_equal(cpu[k], expected)
        for name, base in (("pixel_error", original), ("change", previous)):
            delta = np.abs(raw.astype(int)-base)
            np.testing.assert_array_equal(trace[name][j], delta.sum((1, 2, 3)))
            key = "board_error" if name == "pixel_error" else "board_change"
            np.testing.assert_array_equal(trace[key][j], delta[..., 16:, 8:56].sum((1, 2, 3)))


def test_order_and_command_counts_cannot_be_repaired_by_temporal_pooling():
    data = fixtures()
    target = data["Speckled_0"]
    raw = target.copy()
    raw[0, [0, 3]] = target[0, [3, 0]]
    row = scores.score(raw, target, data["starts"], data["actions"], data["counts"], True)
    assert row["exact_frames"] == row["winner_frames"] == row["joint_frames"] == 6
    assert row["exact_clips"] == row["command_correct"] == row["joint_clips"] == 1
    assert row["by_count"]["0"]["joint_clips"] == 1
    assert row["by_count"]["1"]["joint_clips"] == 0
    assert row["by_position"]["1"]["joint_frames"] == 1
    assert row["by_position"]["3"]["joint_frames"] == 2
    assert row["by_command"]["C"]["joint_frames"] == 1
    assert row["by_command"]["R"]["joint_frames"] == 1
    assert row["board_mae"] > 0 and row["edge_mae"] > 0
    np.testing.assert_array_equal(raw.sum(1), target.sum(1))


def test_transient_failure_between_saves_and_dim_identity():
    data = fixtures()
    target = data["Speckled_0"]
    changed = target.copy()
    tile(changed[0, 2], 11)[:] = 37
    patch(changed[1, 1], 2)[:] = 100
    _, trace = ev.repeat(Replay([target, changed, target]), data, "Speckled", 0,
                         "cpu", saves=(1, 3), capture=False)
    truth = scores.cohorts(trace, True)
    row = scores.score(target, target, data["starts"], data["actions"], data["counts"], True,
                       trace, truth, 3)
    assert row["joint_clips"] == 2 and row["strict_frames"] == 8
    h = row["history"]
    assert h["command"]["uninterrupted"] == 2 and h["strict_command"]["uninterrupted"] == 1
    assert h["board"]["uninterrupted"] == 1 and h["joint"]["uninterrupted"] == 0
    assert h["joint"]["recovered"] == 2 and h["joint"]["first_error"] == 2
    assert row["by_count"]["1"]["history"]["block"]["ever_wrong"] == 1
    assert scores.decision({"1": row, "1000": row}) == dict(first_pass=True, endpoint=True, uninterrupted=False)


def test_threshold_on_unrounded_joint_counts():
    rows = {"1": dict(clips=792, joint_clips=785),
            "1000": dict(history=dict(joint=dict(endpoint=784, uninterrupted=783)))}
    assert scores.decision(rows) == dict(first_pass=True, endpoint=False, uninterrupted=False)
