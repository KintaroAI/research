"""Task 00410. Synthetic inputs keep registration and scoring independent of the archive."""
import numpy as np
import pytest

import driftmap as d
import driftmap_scores as scores


def test_matching_sign_no_motion_and_ambiguity():
    old = np.zeros((3, 64, 64), np.uint8)
    old[0, 18:21, 18:23] = 211
    old[1, 18:21, 18:23] = 255
    old[2, 18:21, 10:15] = old[2, 18:21, 26:31] = 235
    now = old.copy()
    now[0] = np.roll(old[0], (-8, 8), (0, 1))
    now[2, 18:21, 18:23] = 235
    step, gain = d.track(old, now)
    scores.motion_check(old, now, step, gain)
    assert tuple(step[0, 11]) == (-8, 8)
    assert gain[0, 11] == 15*211**2
    assert not step[1].any() and not gain[1].any()
    assert tuple(step[2, 18]) == (0, 8)


def test_twenty_percent_inclusive():
    # Moving the candidate left by eight removes exactly one of five mismatch units.
    old = np.zeros((2, 64, 64), np.uint8)
    now = np.zeros_like(old)
    now[:, 1, 9] = 255
    old[:, 1, 1] = old[:, 1, 9] = 255
    old[:, 2, 2] = old[:, 2, 10] = 2
    old[:, 4, 12] = 1
    old[1, 4, 5] = old[1, 4, 13] = 1
    step, gain = d.track(old, now)
    assert tuple(step[0, 1]) == (0, 8) and gain[0, 1] == 1
    assert not step[1, 1].any() and not gain[1, 1]


@pytest.mark.parametrize("horizon", [7, 8])
def test_collision_clipping_and_fallback(horizon):
    step = np.zeros((2, 64, 2), np.int8)
    gain = np.zeros((2, 64), np.int32)
    step[:, [0, 2, 7, 63]] = [(0, 8), (0, -8), (-4, 0), (4, 4)]
    gain[:, [0, 2, 7, 63]] = [[2, 2, 1, 1], [1, 2, 1, 1]]
    owner, covered = d.project(step, gain, horizon)
    expected, footprint = scores.transport_check(step, gain, horizon)
    assert np.array_equal(covered, footprint) and np.array_equal(owner, expected)
    assert owner[:, 2, 11].tolist() == [0, 2]
    assert owner[0, 2, 23] == 2 and not covered[0, 2, 23]
    assert covered[0, :4, 56:].all() and not covered[0, 4:8, 56:].any()
    assert covered[0, 60:, 60:].all()


def test_selects_destination_pixel():
    ids = np.array([[9, 4]], np.uint8)
    hard = np.full((1, 8, 8), 9, np.uint8)
    hard[:, 0, 0] = 4
    pair = np.zeros((1, 2, 64, 64), np.float32)
    pair[:, 1, 0, 20] = .75
    owner = np.full((1, 64, 64), 1, np.uint8)
    owner[:, 0, 20] = 0
    choices, pixels = d.transport(ids, hard, pair, owner)
    assert choices[0, 0, 20] == 4 and choices[0, 0, 19] == 9
    assert pixels.sum() == pixels[0, 0, 20] == .75


def test_moving_counts_skip_ties_only_for_wins():
    last = np.array([[[255, 15, 16, 0]]], np.uint8)
    truth = np.zeros_like(last)
    fixed = np.zeros_like(last, bool)
    shifted = np.array([[[True, True, True, False]]])
    pair = np.array([[[[1, 1, .5, 0]], [[0, .5, .5, 1]]]], np.float32)
    item = scores.pixel_stats(pair, last, truth, fixed, shifted)
    assert item["changed"] == 3 and item["both"]["total"] == 2
    assert item["both"]["eligible"] == 1
    assert item["both"]["Drift"] == dict(wins=1, sse=.25)


def test_authentication_precedes_input_access(tmp_path):
    (tmp_path/"SHA256RESULT").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unexpected vm-00393"):
        d.verify(tmp_path)
