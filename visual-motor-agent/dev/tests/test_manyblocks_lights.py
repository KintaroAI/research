"""Task 00454. A correct final board may have been wrong during feedback."""
import numpy as np

from manyblocks_lights import split


def test_lit_is_a_group_for_board_correctness():
    exact = np.full((1000, 4), 4, np.uint8)
    exact[100, 1] = 3
    exact[-1, 2] = 0
    rows = split(exact, np.array([True, False, True, False]))
    assert rows["lit"]["endpoint"] == rows["lit"]["uninterrupted"] == 1
    assert rows["unlit"]["endpoint"] == 2 and rows["unlit"]["uninterrupted"] == 1
