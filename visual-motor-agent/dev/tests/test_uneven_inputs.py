"""Task 00364. Unequal visit lengths, paired transitions and continuous cursors."""
from collections import Counter

import numpy as np
import pytest

import uneven_inputs as I


def test_equal_exposures_and_every_ordered_transition_twice():
    order, lengths = I.schedule()
    assert order.dtype == np.uint8 and lengths.dtype == np.int64
    assert order.shape == lengths.shape == (60,) and order[-1] == 5
    assert I.WORLDS == ("A", "Discs", "D", "E", "Breakout", "F")
    assert order[:8].tolist() == [4, 0, 4, 5, 4, 1, 0, 3]
    assert lengths[:8].tolist() == [512, 192, 1152, 768, 192, 1152, 2976, 2976]
    pairs = Counter(zip([5, *order[:-1]], order, strict=True))
    assert pairs == {(a, b): 2 for a in range(6) for b in range(6) if a != b}
    for i in range(6):
        assert tuple(sorted(lengths[order == i])) == I.DURATIONS
        assert lengths[order == i].sum() == 8000
    assert lengths.sum() == I.LENGTH == I.SAVES[-1] == 48000


@pytest.mark.parametrize("seed", [356, 362])
def test_rejects_reuse_of_prior_pages(seed):
    first = I.boards(I.SEED, 40)
    first[0] = I.boards(seed, 1)[0]
    with pytest.raises(ValueError, match="Repeated board"):
        I.validate(I.R.pages(first))


def test_motion_continues_letters_restart_and_wrap_at_variable_boundaries():
    order = np.array([5, 4, 1, 2, 0, 3, 1, 4, 2, 3, 0, 5], np.uint8)
    lengths = np.array([150, 20, 30, 10, 29, 19, 5, 3, 21, 130, 23, 18], np.int64)
    first = I.boards(I.SEED, 8)
    phase = np.arange(8, dtype=np.uint8) % 7
    images = I.render(I.R.pages(first))
    prefix = np.arange(31*64*64, dtype=np.uint8).reshape(31, 64, 64)
    discs = np.broadcast_to(np.arange(35, dtype=np.uint8)[:, None, None], (35, 64, 64))
    court, hits = discs[:23]+100, np.arange(23) % 3 == 1
    frames, record = I.assemble(prefix, order, lengths, first, phase, images, discs, court, hits)
    labels = np.repeat(order, lengths)
    np.testing.assert_array_equal(record["labels"], labels, strict=True)
    np.testing.assert_array_equal(record["lengths"], lengths, strict=True)
    np.testing.assert_array_equal(frames[:31], prefix, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 1], discs, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 4], court, strict=True)
    np.testing.assert_array_equal(record["success"][labels == 4], hits, strict=True)
    assert not record["success"][labels != 4].any()
    for visit, board in ((0, 3), (3, 1), (4, 0), (5, 2), (8, 5), (9, 6), (10, 4), (11, 7)):
        expected = np.repeat(images[board], 7, axis=0)
        t = np.arange(lengths[visit])
        actual = frames[31+lengths[:visit].sum()+t]
        np.testing.assert_array_equal(actual, expected[(t+phase[board]) % 112], strict=True)
