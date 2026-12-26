"""Task 00461. Catch time shifts, dark commands and wrong scene groupings."""
from copy import deepcopy

import numpy as np
import pytest

import cursorblock_world as game
import square_world as strip
from wanboard_verify import check_inputs, check_timing, compare, counts, readout, short, warm


def target_for(actions):
    images = np.empty((*actions.shape, 64, 64), np.uint8)
    for i, j in np.ndindex(actions.shape):
        images[i, j] = game.draw(1, 7, 18)
        x = strip.X[actions[i, j]]
        images[i, j, 4:10, x:x+8] = 225
    return images


def test_correct_winner_ties_and_exact_brightness_boundary():
    actions = np.zeros((1, 4), np.int8)
    target = target_for(actions)
    images = target.copy()
    images[:, :, 4:12, 8:16] = 114
    images[:, :, 4:7, 8:16] = 115
    images[0, 1, 4, 8] -= 1
    images[0, 2:, 4:12, 18:26] = images[0, 2:, 4:12, 8:16]
    images[0, 3, 4, 18] += 1
    masks = readout(images, target, actions)
    assert masks["board"].all()
    assert masks["winner"].tolist() == [[True, True, False, False]]
    assert masks["command"].tolist() == [[True, False, False, False]]


def test_refresh_in_first_tail_frame_and_wrong_board_before_tail():
    actions = np.zeros((3, 32), np.int8)
    actions[0, 24] = actions[1, 23] = 4
    target = target_for(actions)
    images = target.copy()
    images[1, 20, 17:24, 17:24] = 37  # Erase the old cursor.
    images[2, 31, 17:24, 9:16] = 122  # One extra obstacle.
    summary = counts(readout(images, target, actions), actions)
    assert summary["all"]["cursor"] == summary["all"]["blocks"] == 95
    assert summary["all"]["ring"] == 96 and summary["by_step"]["blocks"][-1] == 2
    assert summary["all"]["board"] == 94 and summary["all"]["all_joint"] == 1
    assert summary["tail"]["all_joint"] == 2 and summary["tail"]["frames"] == 24
    assert summary["refresh"]["clips"] == summary["refresh"]["all_joint"] == 1
    assert summary["stable"]["clips"] == 2 and summary["stable"]["board"] == 15
    assert summary["all"]["mae"] == np.abs(images.astype(int)-target).mean()
    saved = deepcopy(summary)
    saved["stable"]["joint"] += 1
    with pytest.raises(ValueError, match="stable joint"):
        compare(summary, saved, "Wan")


def test_short_uses_dark_predecessor_with_every_obstacle():
    states = np.full((1, 5, 12), -1, np.int16)
    states[0, :, :4] = [0, 8, 2, 15]
    states[0, 1:, 0] = 1
    clean = target_for(np.ones((1, 4), np.int8))
    probes = dict(starts=states, actions=np.ones((1, 4), np.int8), Speckled_0=clean, Speckled_25=clean+1)
    data = short(probes, 25)
    expected = game.paint(game.draw(0, 8, 2), 15)
    np.testing.assert_array_equal(data["anchor"][0], expected)
    np.testing.assert_array_equal(data["source"], clean+1)
    np.testing.assert_array_equal(data["target"], clean)
    sample = dict(data, Wan=clean, Moving=clean)
    check_inputs(sample, data)
    with pytest.raises(ValueError, match="anchor"):
        check_inputs(dict(sample, anchor=sample["target"][:, 0]), data)


def test_warm_join_preserves_all_commands_and_the_first_real_future():
    events = np.array([[3, 4, 2, 4]*8], np.int8)
    states = np.array([[(0, 1, 2), (1, 1, 2), (1, 0, 3), (0, 0, 3)]*8 + [(0, 1, 2)]], np.int16)
    lights = strip.lights(32, 123)[:, 0][None]
    images = np.stack([game.signal(*states[0, i+1], strip.COMMANDS[cmd], lights[0, i])[0]
                       for i, cmd in enumerate(events[0])])[None]
    probes = dict(previous=states[:, :25], future=states[:, 25:], prior_actions=events[:, :24],
                  teacher=events[:, 24:], prior_lights=lights[:, :24], target_lights=lights[:, 24:],
                  target=images[:, 24:])
    rebuilt = warm(probes)
    np.testing.assert_array_equal(rebuilt["source"], images)
    np.testing.assert_array_equal(rebuilt["anchor"][0], game.draw(0, 1, 2))
    with pytest.raises(ValueError, match="true futures"):
        warm(dict(probes, target=np.roll(probes["target"], 1, axis=1)))


def test_anchor_adds_one_only_to_wan_and_partial_batches_are_excluded():
    timings = {}
    for label, n, groups in (("Warm", 22, 8), ("Clean", 99, 1), ("Noisy", 99, 1)):
        timings[label] = dict(Moving=dict(samples=n, median=1., codes=[groups, 64, 4, 4]),
                              Wan=dict(samples=n, median=20., codes=[16, groups+1, 8, 8]))
    run = dict(batch=8, precision="float32", prefix_max_abs=0., timing_ms=timings)
    check_timing(run)
    timings["Warm"]["Wan"]["codes"][1] = 8
    with pytest.raises(ValueError, match="latent dimensions"):
        check_timing(run)
    timings["Warm"]["Wan"]["codes"][1] = 9
    timings["Warm"]["Moving"]["samples"] = 23
    with pytest.raises(ValueError, match="timing"):
        check_timing(run)
