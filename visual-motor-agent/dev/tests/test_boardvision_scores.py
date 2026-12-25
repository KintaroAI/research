"""Synthetic test clips for raw board, contrast, command and stability scoring."""
import numpy as np

from boardvision_scores import THRESHOLD, change, decision, edges, score, templates
from cursorhorizon import templates as raw_templates
import cursorblock_world as world
import square_world


def fixture():
    starts = np.tile(np.array([[35, 0, -1], [0, 3, 1], [17, 17, 16]], np.int16), (2, 1))
    groups = np.tile(np.array(["empty", "blocked", "overlap"], "S8"), 2)
    actions = np.array(list("???URC"), "S1")
    target = np.empty((6, 4, 64, 64), np.uint8)
    for i, (c, g, b) in enumerate(starts):
        target[i] = world.draw(c, g, b) if b >= 0 else square_world.draw(c, g)
        if i >= 3:
            x = (8, 38, 48)[i-3]
            target[i, :, 4:10, x:x+8] = 225
    return target, starts, actions, groups


def test_raw_sprites_match_and_overlap_counted_once():
    np.testing.assert_array_equal(templates().reshape(5, 7, 7), raw_templates())
    data = fixture()
    row = score(data[0], *data, batch=2)
    assert row["exact_clips"] == 6 and row["exact_frames"] == 24
    assert row["command_correct"] == row["lit"] == 3 and not row["false_positive"]
    assert row["object_pixels"] == 2*(2+3+2)*49*4
    assert row["groups"]["overlap"]["object_pixels"] == 2*2*49*4
    assert not any(row[k] for k in row if k.endswith("_mae"))
    assert row == score(data[0], *data, batch=5)


def test_hallucinated_block_and_missing_cursor_fail_whole_clips_even_once():
    data = fixture()
    x = data[0].copy()
    x[0, 1, 25:32, 9:16] = 122
    x[1, 2, 17:24, 9:16] = 37
    # Two copies of the goal in an overlap scene.
    x[2, 3, 17:24, 9:16] = data[0][0, 0, 17:24, 9:16]
    row = score(x, *data)
    assert row["exact_frames"] == 21 and row["exact_clips"] == 3 and row["tied_frames"] == 0
    assert row["cursor_frames"] == row["goal_frames"] == row["block_frames"] == 23
    assert row["groups"]["empty"]["object_mae"] == 0
    assert row["object_mae"] == (168-37)*9/row["object_pixels"]


def test_nearest_template_tie_cannot_win_by_class_order():
    data = fixture()
    x = data[0].copy()
    # At the midpoint over all 16 ring pixels the blank and ring templates are tied.
    ring = data[0][0, 0, 17:24, 9:16] == 246
    x[0, 0, 25:32, 9:16][ring] = [141, 142]*8
    row = score(x, *data)
    assert row["tied_frames"] == 1 and row["exact_frames"] == 23 and row["exact_clips"] == 5


def test_pixel_error_in_gutter_is_not_charged_to_the_object():
    data = fixture()
    x = data[0].copy()
    x[0, 0, 16, 8] += 10
    x[0, 0, 15, 8] += 20
    row = score(x, *data)
    assert row["pixel_mae"] == 30/(24*64*64)
    assert row["board_mae"] == 10/(24*48*48)
    assert row["object_mae"] == row["edge_mae"] == 0


def test_signed_edge_reversal_is_charged_in_both_orientations():
    target = np.array([[[[20, 84, 21, 201]]]], np.int16)
    delta = np.array([[[[64, -64, 0, 0]]]], np.int16)
    # +64 becomes -64. The -63 neighbor is outside the clean mask.
    for a, d in ((target, delta), (target.swapaxes(2, 3), delta.swapaxes(2, 3))):
        count, total = edges(a, d)
        assert count.tolist() == [2] and total.tolist() == [128]


def test_brightest_command_and_false_light_use_separate_rules():
    data = fixture()
    x = data[0].copy()
    x[0, :, 4:12, 8:16] = 114
    x[0, :, 4:7, 8:16] = 115
    x[1, :, 4:12, 8:16] = 114
    x[3, :, 4:12, 8:16] = 49  # Dim but the unique brightest of five.
    x[4, :, 4:12, 18:26] = x[4, :, 4:12, 38:46]  # Tie.
    row = score(x, *data)
    assert x[0, :, 4:12, 8:16].mean() == THRESHOLD == 114.375
    assert row["false_positive"] == row["lit_below_threshold"] == 1
    assert row["command_correct"] == 2 and row["lit_ties"] == 1
    assert row["command_mae"] == (48*176+16)/(3*64)
    assert row["exact_clips"] == 6 and row["board_mae"] == 0


def test_strict_clean_guard_and_improvement_vs_inclusive_quality_thresholds():
    row = dict(exact_clips=99, clips=100, command_correct=99, lit=100, edge_mae=10.)
    clean = {"0": row, "50": row}
    denoise = {"0": row, "50": dict(row, exact_clips=95, edge_mae=9.)}
    result = decision(clean, denoise)
    assert result["denoise"] and result["crisp"] == dict(Clean=True, Denoise=True)
    denoise["0"] = dict(row, exact_clips=98)
    assert not decision(clean, denoise)["denoise"]
    denoise["0"] = row
    denoise["50"]["edge_mae"] = 10.
    assert not decision(clean, denoise)["denoise"]


def test_stability_uses_final_minus_previous():
    data = fixture()
    old = score(data[0], *data)
    final = dict(old, exact_clips=4, edge_mae=3.25)
    assert change(old, final)["exact_clips"] == -2 and change(old, final)["edge_mae"] == 3.25
