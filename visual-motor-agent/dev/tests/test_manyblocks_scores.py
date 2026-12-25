"""Synthetic nested boards, with errors affecting different tiles and passes."""
import numpy as np
import pytest

import boardvision_scores as prior
import manyblocks_scores as scores
import square_world


def cell(images, pos):
    y, x = 17+8*(pos//6), 9+8*(pos % 6)
    return images[..., y:y+7, x:x+7]


def fixture():
    counts = np.tile(np.arange(11, dtype=np.uint8), 2)
    starts = np.full((22, 12), -1, np.int16)
    actions = np.repeat(np.array([b"?", b"D"], "S1"), 11)
    target = np.empty((22, 4, 64, 64), np.uint8)
    for i, k in enumerate(counts):
        starts[i, :2] = 34, 35 if i < 11 else 34
        starts[i, 2:k+2] = np.arange(k)
        target[i] = square_world.draw(*starts[i, :2])
        for j in range(k):
            cell(target[i], j)[:] = 122
        if i >= 11:
            target[i, :, 4:10, 18:26] = 225
    return target, starts, counts, actions


def test_all_counts_overlap_and_absence():
    data = fixture()
    scores.validate_layouts(*data[1:])
    row = scores.score(data[0], *data)
    assert row["exact_clips"] == row["block_clips"] == row["goal_clips"] == row["cursor_clips"] == 22
    assert row["block_tiles"] == row["kept_blocks"] == 110
    assert row["object_pixels"] == (110+33)*4*49
    assert row["command_correct"] == 11 and not row["false_positive"]
    for k in range(11):
        sub = row["by_count"][str(k)]
        assert sub["clips"] == 2 and sub["kept_blocks"] == 2*k
        assert sub["kept_block_frames"] == sub["block_tile_frames"] == 8*k
        assert sub["exact_frames"] == 8 and sub["edge_mae"] == sub["object_mae"] == 0


def test_mixed_frame_error_extra_block_and_obstacle_confusion():
    data = fixture()
    x = data[0].copy()
    cell(x[10], 9)[:] = cell(x[10], 34)
    cell(x[10, 3], 8)[:] = 37
    cell(x[0, 1:3], 0)[:] = 122
    row = scores.score(x, *data)
    assert row["exact_clips"] == 20 and row["exact_frames"] == 82
    assert row["cursor_clips"] == 21 and row["goal_clips"] == 22 and row["block_clips"] == 20
    assert row["kept_blocks"] == 108 and row["kept_block_frames"] == 435
    assert row["blocks_to_cursor"] == row["blocks_mixed"] == 1
    assert row["extra_blocks"] == 1 and row["extra_block_frames"] == 2
    assert row["by_count"]["0"]["extra_blocks"] == 1


def test_any_tie_rejects_frame_but_other_block_tiles_still_count():
    data = fixture()
    x = data[0].copy()
    ring = cell(x[1, 0], 35) == 246
    cell(x[1, 1], 9)[ring] = [141, 142]*8
    row = scores.score(x, *data)
    assert row["tied_frames"] == 1 and row["exact_frames"] == 87
    assert row["cursor_clips"] == row["block_clips"] == row["goal_clips"] == 21
    assert row["kept_blocks"] == 110 and not row["extra_blocks"]


def test_zero_and_one_block_agree_with_original_reader():
    target, starts, counts, actions = (v[[0, 1, 12]] for v in fixture())
    frames = target.copy()
    frames[:, 1, 4:12, 8:16] = 177
    frames[1, :, 17:24, 9:16] = 37
    frames[0, :, 4:12, 8:16] = 115
    frames[2, :, 4:12, 18:26] = 48
    expected = prior.measure(frames, target, starts[:, :3], actions)
    got = scores.measure(frames, target, starts, actions)
    for key in expected:
        np.testing.assert_array_equal(expected[key], got[key])
    assert got["false_positive"].sum() == got["lit_below_threshold"].sum() == 1


@pytest.mark.parametrize("pos", [0, 34, 35, 36, -1])
def test_reject_duplicate_collision_or_invalid_block(pos):
    _, starts, counts, actions = fixture()
    starts[2, 3] = pos
    with pytest.raises(ValueError):
        scores.validate_layouts(starts, counts, actions)

def test_feedback_history_includes_temporary_losses_by_count():
    data = fixture()
    target, starts, counts, actions = data
    frames = target.copy()
    cell(frames[10], 8)[:] = 37
    frames[2, :, 4:12, 18:26] = 115
    passes = [frames, target, frames, target]
    trace = {}
    for i in range(1, 4):
        v = scores.measure(passes[i], target, starts, actions)
        for key in scores.loop.COUNTS+scores.loop.FLAGS[:-1]+scores.loop.SUMS[:2]:
            trace.setdefault(key, []).append(v[key])
    delta = np.abs(frames.astype(np.int16)-target)
    trace.update(change=[delta.sum((1, 2, 3))]*3,
                 board_change=[delta[..., 16:, 8:56].sum((1, 2, 3))]*3,
                 two_cycle=[np.zeros(len(frames), bool)]+[delta.any((1, 2, 3))]*2)
    trace = {k: np.asarray(v, np.uint8 if k in scores.loop.COUNTS else
                          bool if k in scores.loop.FLAGS else np.int32) for k, v in trace.items()}
    lit = actions != b"?"
    scores.loop.validate(trace, lit, 3)
    truth = scores.loop.cohorts(trace, lit)
    row = scores.score(target, *data, trace, truth, 3)
    assert row["fixed"] == 20 and row["two_cycle"] == 2
    assert row["history"]["board"]["endpoint"] == row["history"]["board"]["retained"] == 22
    assert row["history"]["board"]["uninterrupted"] == 21
    assert row["history"]["joint"]["uninterrupted"] == 20
    assert row["by_count"]["10"]["history"]["block"]["recovered"] == 1
    assert row["by_count"]["2"]["history"]["unlit"]["first_error"] == 2
    assert row["history"]["lit"]["first_error"] is None
    assert scores.stability(row)["stable"]
    with pytest.raises(ValueError, match="Trace differs"):
        scores.score(frames, *data, trace, truth, 3)


def test_improvement_compares_retention_not_just_the_final_count():
    def row(initial, retained):
        return {"history": {"board": dict(initial=initial, retained=retained)}}

    assert scores.better(row(100, 92), row(90, 84))
    assert not scores.better(row(0, 0), row(100, 100))
    assert not scores.better(row(100, 92), row(200, 184))
    assert scores.retained(dict(initial=100, retained=99))
    assert not scores.retained(dict(initial=99, retained=98))
    assert not scores.retained(dict(initial=0, retained=0))


def test_first_pass_requires_both_clean_and_noisy_accuracy():
    ok = dict(exact_clips=198, clips=200, command_correct=99, lit=100, unlit=100, false_positive=1,
              history={k: dict(initial=100, retained=99) for k in ("board", "lit")})
    loops = {"0": {"1000": ok}, "25": {"1000": ok}}
    final = dict.fromkeys(loops, ok)
    assert scores.decision(final, loops)["first_pass"]
    final["25"] = dict(ok, exact_clips=197)
    assert not scores.decision(final, loops)["first_pass"]
    final["25"] = dict(ok, command_correct=98)
    assert not scores.decision(final, loops)["first_pass"]
