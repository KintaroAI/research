"""The big plus cannot obscure a goal or cross into another tile."""
import numpy as np

from wancursor import enlarge
import square_world


def test_all_locations_and_goal_overlap():
    originals = square_world.boards()
    bigger = enlarge(originals)
    np.testing.assert_array_equal(bigger[..., :16, :], originals[..., :16, :])
    np.testing.assert_array_equal(bigger == 246, originals == 246)
    y, x = np.ogrid[:64, :64]
    for pos in range(36):
        dx, dy = abs(x-12-8*(pos%6)), abs(y-20-8*(pos//6))
        plus = ((dx <= 1) & (dy <= 4)) | ((dx <= 4) & (dy <= 1))
        expected = plus & (originals[pos] != 246)
        np.testing.assert_array_equal(bigger[pos] == 168, expected)
        np.testing.assert_array_equal(bigger[pos][~expected], originals[pos][~expected])
        assert plus.sum() == (42 if pos >= 30 else 45)


def test_sequence_and_anchor_use_same_enlargement():
    x = square_world.boards()[0, [1, 0, 35]].copy()
    before = x.copy()
    np.testing.assert_array_equal(enlarge(x), enlarge(x[None])[0])
    np.testing.assert_array_equal(x, before)
