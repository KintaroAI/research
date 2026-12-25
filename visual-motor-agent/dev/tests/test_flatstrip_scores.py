"""Synthetic examples of paired raw readout and rounded strip feedback."""
import numpy as np
import pytest

import flatstrip_scores as scores
import square_world


def examples():
    x = np.broadcast_to(square_world.draw(34, 35), (2, 4, 64, 64)).copy()
    x[1, :, 17:24, 9:16] = 122
    starts = np.full((2, 12), -1, np.int16)
    starts[:, :2] = 34, 35
    starts[1, 2] = 0
    return x, starts, np.arange(2, dtype=np.uint8), np.array([b"U", b"C"])


def test_all_five_means_are_per_frame_with_even_ties():
    raw = examples()[0]
    feed = raw.copy()
    for j in range(5):
        x = 8+10*j
        for i in range(4):
            level = 50+10*j+i
            raw[:, i, 4:8, x:x+8] = level
            raw[:, i, 8:12, x:x+8] = level+1
            feed[:, i, 4:12, x:x+8] = level+(level % 2)
    scores.check_feed(raw, feed)
    feed[0, 1, 5, 28] += 1
    with pytest.raises(ValueError):
        scores.check_feed(raw, feed)


@pytest.mark.parametrize("y,x", [(2, 7), (4, 16), (16, 8), (63, 63)])
def test_no_other_pixel_changes(y, x):
    raw = examples()[0]
    feed = raw.copy()
    feed[0, 0, y, x] += 1
    with pytest.raises(ValueError):
        scores.check_feed(raw, feed)


def test_speckle_pattern_error_is_relative_to_the_original_target():
    raw, starts, counts, codes = examples()
    feed = raw.copy()
    for i, x in enumerate((8, 48)):
        raw[i, :, 4:12, x:x+8] = square_world.lights(1, 70+i)[0]
        feed[i, :, 4:12, x:x+8] = 181
    row = scores.score(raw, feed, raw, starts, counts, codes, "Speckled")
    assert row["command_mae"] == 0 and row["square_mean"] == 180.75
    assert row["feed"]["command_mae"] == (3*44+133)/4
    assert row["feed"]["square_std"] == 0 and row["feed"]["square_mean"] == 181
    for k in ("0", "1"):
        assert row["by_count"][k]["feed"]["command_correct"] == 1


def test_off_measures_assigned_square_and_false_activation():
    target, starts, counts, codes = examples()
    raw = target.copy()
    raw[0, :, 4:12, 28:36] = 170
    raw[1, :, 4:12, 48:56] = np.array([48, 49, 51, 54])[:, None, None]
    row = scores.score(raw, raw, target, starts, counts, codes, "Off")
    assert row["feed"]["command_mae"] is None
    assert row["feed"]["false_positive"] == 1
    assert row["by_count"]["1"]["feed"]["square_change"] == 2
    assert row["by_count"]["0"]["feed"]["square_mean"] == 48


def test_rounding_can_change_the_winner_without_changing_raw_scores():
    target, starts, counts, codes = examples()
    raw = target.copy()
    raw[0, :, 4:12, 8:16] = 180
    raw[0, :, 4:12, 18:26] = 180
    feed = raw.copy()
    raw[0, :, 4:7, 8:16] = 181
    row = scores.score(raw, feed, target, starts, counts, codes, "Uniform")
    assert row["command_correct"] == 1 and row["lit_ties"] == 1
    assert row["feed"]["command_correct"] == 0 and row["feed"]["lit_ties"] == 2


def test_pair_direction_and_recovery_checked_against_history():
    raw = np.array([[1, 1, 1, 1], [0, 1, 1, 0], [1, 1, 0, 0]], bool)
    old = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 0]], bool)
    counts = np.array([0, 0, 1, 1])
    row = dict(history=dict(board=scores.loop.history(raw)))
    reference = dict(history=dict(board=scores.loop.history(old)))
    matched = scores.compare(raw, old, counts, row, reference)
    assert matched["endpoint"] == dict(win=2, loss=1, both=0, neither=1)
    assert matched["uninterrupted"] == dict(win=1, loss=0, both=0, neither=3)
    assert matched["by_count"]["1"]["endpoint"]["loss"] == 1
    with pytest.raises(ValueError):
        scores.compare(raw, old, counts, reference, row)
