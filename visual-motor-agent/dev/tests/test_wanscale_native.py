"""Exercise native-resolution scores without introducing a second video inference."""
import numpy as np
import pytest

import cursorblock_world as game
from square_world import X
from wanscale_native import read
import wancursor_scores as reader


@pytest.mark.parametrize('scale', [1, 2, 3, 4])
def test_native_reference_includes_overlap_and_lights(scale):
    commands = np.tile(np.arange(5), (7, 1))
    frame = np.stack([game.draw(i, i if i % 2 else 35, 24) for i in range(7)])
    film = np.repeat(frame[:, None], 5, axis=1)
    for k, x in enumerate(X):
        film[:, k, 4:12, x:x+8] = 170
    film[-1, 1, 4:12, X[2]:X[2]+8] = 170
    expected = reader.read(film, False)[0]
    labels, command = read(film.repeat(scale, -2).repeat(scale, -1), commands, scale)
    np.testing.assert_array_equal(labels, expected, strict=True)
    assert not command[-1, 1] and command.sum() == command.size-1


def test_native_strict_threshold_uses_full_image_sum():
    film = np.zeros((1, 2, 128, 128), np.uint8)
    film[..., 8:24, 16:32] = 114
    film[..., 8:14, 16:32] = 115
    film[0, 1, 8, 16] -= 1
    _, command = read(film, np.zeros((1, 2), int), 2)
    np.testing.assert_array_equal(command, [[True, False]])
