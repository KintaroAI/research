"""Independent tests for dream timing, anti-loop conditions, command loss and lesson scoring."""
import hashlib

import numpy as np
import pytest

import dreamlesson_verify as audit


def test_eligibility_excludes_first_step_goal_and_end_of_budget():
    count = audit.START+5
    starts = np.tile(np.array([0, 3, 0]), (count, 1))
    starts[-3, 0] = 3
    step = np.ones(count, np.int32)
    step[-5:] = [0, 1, 4, 28, 29]
    ids, scripts = audit.branch_plan(dict(before=starts, step=step))
    np.testing.assert_array_equal(ids, [audit.START+1, audit.START+3])
    rng = np.random.default_rng(48601)
    draws = rng.integers(0, 4, (audit.STOP, 4, 3), dtype=np.int8)
    np.testing.assert_array_equal(scripts[:, :, 1:], draws[ids])
    np.testing.assert_array_equal(scripts[:, :, 0], np.tile(np.arange(4), (2, 1)))


def test_tie_break_revisit_wrong_layout_and_post_arrival_readability():
    starts = np.tile(np.array([0, 3, 0]), (5, 1))
    paths = np.broadcast_to(starts[:, None, None], (5, 4, 4, 3)).copy()
    paths[..., 0] = [1, 2, 3, 4]
    paths[0, 3, 0, 0] = 3
    paths[1, 0, 3, 1] = -1
    paths[2, 0, 1, 0] = 0
    paths[2, 1, 1, 0] = 1
    paths[2, 2, 2, 2] = 1 << 4
    paths[3, :, 1, 1] = 4
    paths[4, :, 3] = [3, 4, 1 << 5]  # readable changes after arrival are allowed
    direction, arrival = audit.choose(starts, paths)
    np.testing.assert_array_equal(direction, [3, 1, 3, -1, 0])
    np.testing.assert_array_equal(arrival, [1, 3, 3, 0, 3])


def test_inputs_preserve_only_real_history_and_raw_feedback_pixels():
    rng = np.random.default_rng(7)
    index = np.array([0, 3])
    film = rng.integers(256, size=(30, 64, 64), dtype=np.uint8)
    lamp = audit.check.lights(2, 991)
    commands = rng.integers(4, size=(2, 4, 4), dtype=np.int8)
    pixels = rng.integers(256, size=(2, 4, 4, 64, 64), dtype=np.uint8)
    expected = hashlib.sha256()
    for r, t in enumerate(index):
        current = np.repeat(film[None, 2*t:2*t+24], 4, 0)
        for step in range(4):
            strip = audit.maze.render(np.zeros((4, 3), np.int64), commands[r, :, step],
                                      np.repeat(lamp[r:r+1], 4, 0))[:, :16]
            for observed in (current[:, -1], pixels[r, :, step]):
                current = np.roll(current, -1, axis=1)
                current[:, -1] = observed
                current[:, -1, :16] = strip
                if not np.shares_memory(observed, pixels):
                    expected.update(current)
    digest, samples = audit.digest_inputs(film, index, lamp, commands, pixels)
    assert expected.hexdigest() == digest
    assert len(samples) == 2
    pixels[:, :, :, :16] = 0
    assert audit.digest_inputs(film, index, lamp, commands, pixels, chunk=1)[0] == digest
    pixels[-1, 2, 2, 17, 33] ^= 1
    assert audit.digest_inputs(film, index, lamp, commands, pixels)[0] != digest


def test_lamp_normalization_ignores_board_and_gap_pixels():
    lamps = audit.check.lights(2, 991)
    directions = np.array([2, 0], np.int8)
    image = audit.maze.render(np.zeros((2, 3), np.int64), directions, lamps)
    image[:, 12:] = 255
    image[:, :, 16:18] = 0
    image[0, 4:12, 8:16] = 255
    loss = np.array([64*(207/255)**2/4096, 0], np.float32)
    audit.lamp_losses(image, directions, lamps, loss)
    with pytest.raises(ValueError, match="lamp supervision"):
        audit.lamp_losses(image, directions, lamps, loss*4096/320)


def test_true_arrival_compares_claimed_step_and_optimality_includes_ties():
    starts = np.array([[0, 7, 0], [0, 7, 0]])
    own = np.array([3, 0], np.int8)
    data = dict(before=starts, actual=audit.maze.step(starts, own)[0],
                actions=own, game=np.arange(2))
    scripts = np.zeros((2, 4, 4), np.int8)
    scripts[:, 1] = [1, 3, 2, 3]
    score = audit.advice(data, audit.maze.distances(starts), np.arange(2),
                         scripts, np.array([1, 1]), np.array([2, 3]))
    assert score["all"]["true"] == score["different"]["false"] == 1
    assert score["all"]["both"] == score["different"]["better"] == 1
