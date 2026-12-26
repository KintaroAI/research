"""Task 00470. Independent checks for enlargement, matched templates and comparisons."""
import numpy as np
import pytest

import wancursor
import wancursor_scores as score
import wancursor_verify as audit


def cases():
    states = np.array([[0, 1, 2], [14, 14, 25], [35, 0, 1]], np.int16)
    commands = np.array([[2, 4, 1]], np.int8)
    images = audit.game.feedback(states, commands.ravel(), audit.game.lights(3, 470))[None]
    return images, commands, states[:, 0]


def test_clean_cross_size_gutters_ring_and_last_row():
    images, _, c = cases()
    larger = audit.draw(images, c)
    np.testing.assert_array_equal(larger, wancursor.enlarge(images))
    np.testing.assert_array_equal(larger[:, :, :16], images[:, :, :16])
    np.testing.assert_array_equal(larger == 246, images == 246)
    assert (larger[0, 0] == 168).sum() == 45
    assert (larger[0, 1] == 168).sum() < 45
    assert (larger[0, 2] == 168).sum() == 42
    assert (larger[0, 2, 63, 51:54] == 168).all()
    original = audit.read(images, False)[0]
    labels, peak = audit.read(larger, True)
    np.testing.assert_array_equal(labels, original)
    np.testing.assert_array_equal(peak[0], c)
    assert labels[0, 1, 14] == 3


@pytest.mark.parametrize("large", [False, True])
def test_direct_costs_match_relative_template_scores_on_arbitrary_pixels(large):
    images = np.random.default_rng(17).integers(256, size=(35, 5, 64, 64), dtype=np.uint8)
    labels, peak = audit.read(images, large)
    expected, best = score.read(images, large)
    np.testing.assert_array_equal(labels, expected, strict=True)
    np.testing.assert_array_equal(peak, best, strict=True)


def test_faint_cross_forced_guess_and_two_cursors_are_not_strictly_readable():
    images, a, _ = cases()
    truth = audit.read(images, False)[0]
    altered = images.copy()
    altered[0, 0][altered[0, 0] == 168] = 65
    altered[0, 2, 17:24, 41:48] = images[0, 0, 17:24, 9:16]
    row = audit.results(altered, truth, a, False)
    assert row["missing"].tolist() == [[True, False, False]]
    assert row["multiple"].tolist() == [[False, False, True]]
    assert row["peak"].tolist() == [[0, 14, -1]]
    assert row["forced"].tolist() == [[True, True, False]]
    assert row["joint"].tolist() == [[False, True, False]]


def test_lamp_ties_and_minimum_intensity_are_separate():
    images, a, _ = cases()
    truth = audit.read(images, False)[0]
    images[0, 0, 4:12, 8:16] = images[0, 0, 4:12, 28:36]
    images[0, 1, 4:12, 48:56] = 114
    images[0, 2, 4:12, 18:26] = 114
    images[0, 2, 4, 18] += 24
    result = audit.results(images, truth, a, False)
    assert result["winner"].tolist() == [[False, True, True]]
    assert result["command"].tolist() == [[False, False, True]]
    assert result["board"].all()


def test_gains_and_losses_have_a_direction():
    first = np.array([0, 1, 1, 1, 0], bool)
    second = np.array([0, 1, 0, 0, 1], bool)
    assert audit.paired(first, second) == dict(both=1, gained=1, lost=2, neither=1)
