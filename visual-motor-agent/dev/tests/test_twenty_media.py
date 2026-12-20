"""Task 00229. Spot checks of the rendered ranked choices and rolling counters."""
import numpy as np
from PIL import ImageColor
import pytest

import twenty_media as M


def fixture():
    frames = np.broadcast_to(np.arange(500).astype(np.uint8)[:, None, None], (500, 64, 64))
    ids = np.full((500, 2), -1, np.int8)
    ids[23:] = [4, 19]
    ids[24:125] = [19, 4]
    ids[125:149] = [4, 7]
    gains = np.zeros((500, 2), np.float32)
    gains[23:] = [.75, .25]
    return frames, ids, gains


def test_running_counts_and_pair_duration():
    _, ids, _ = fixture()
    age, ((inside, n), (transition, m)) = M.counts(ids)
    assert (n[-1], m[-1], inside[-1], transition[-1]) == (404, 72, 1, 1)
    assert list(age[[23, 24, 124, 125, 148, 149]]) == [1, 2, 102, 1, 24, 1]


def test_dashboard_aligns_squares_weights_and_history():
    frames, ids, gains = fixture()
    rows = np.arange(20)
    for t, image in enumerate(M.dashboard("switch", frames, ids, gains)):
        assert image[220, 200, 1] == t
        lamps = image[180+99*(rows//5), 510+99*(rows%5)]
        expected = np.tile(ImageColor.getrgb(M.CARD), (20, 1))
        if t >= 23:
            for j, color in zip(ids[t], M.COLORS):
                expected[j] = ImageColor.getrgb(color)
                y = 656+13*int(j)
                np.testing.assert_array_equal(image[y, 51+3*t], expected[j])
            np.testing.assert_array_equal(image[239, 1150], expected[ids[t, 0]])
            np.testing.assert_array_equal(image[239, 1500], expected[ids[t, 1]])
        np.testing.assert_array_equal(lamps, expected)
        if t == 25:
            break
    ids[0] = 1
    with pytest.raises(ValueError, match="startup"):
        next(M.dashboard("switch", frames, ids, gains))
