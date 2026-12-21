"""Task 00234. Check the complete printed alphabet without opening the evaluation split."""
import string

import numpy as np

from world.printed_glyphs import ALPHABET, glyphs


def test_bitmap_alphabet_and_separation():
    assert ALPHABET == "".join(sorted("\n !$&',-.3:;?" + string.ascii_letters))
    table = glyphs()
    assert table.shape == (65, 8, 8) and table.dtype == np.uint8
    np.testing.assert_array_equal(np.unique(table), [22, 225])
    assert (table[:, 7] == 22).all() and (table[:, :, [0, 6, 7]] == 22).all()
    # Include the unrevealed cell. A single flipped pixel cannot cause ambiguity.
    tiles = np.concatenate((table, np.full_like(table[:1], 22)))
    left, right = np.triu_indices(len(tiles), 1)
    assert np.count_nonzero(tiles[left] != tiles[right], axis=(1, 2)).min() >= 4


def test_visible_space_and_return():
    table = glyphs()
    space = table[ALPHABET.index(" ")]
    newline = table[ALPHABET.index("\n")]
    assert (space[6, 1:6] == 225).all() and (space[:6] == 22).all()
    assert (newline[:5, 5] == 225).all() and (newline[4, 1:6] == 225).all()
    assert (newline[[2, 3, 5, 6], [3, 2, 2, 3]] == 225).all()


def test_square_scaling_and_fresh_tables():
    original = glyphs()
    for size in (8, 16, 32):
        table = glyphs(size)
        assert table.shape == (65, size, size) and table.dtype == np.uint8
        zoom = size//8
        for y, x in np.ndindex(zoom, zoom):
            np.testing.assert_array_equal(table[:, y::zoom, x::zoom], original)
        table.fill(0)
    np.testing.assert_array_equal(glyphs(), original)
    for bad in (0, 7, 12, 24, 64):
        with np.testing.assert_raises(ValueError):
            glyphs(bad)
    with np.testing.assert_raises(TypeError):
        glyphs(8.5)
