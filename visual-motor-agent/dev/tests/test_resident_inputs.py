"""Task 00356. Every ordered transition twice, including the previous F."""
from collections import Counter

import numpy as np
import pytest

import resident_inputs as I


def test_circuit_begins_after_f():
    order = I.schedule()
    assert order.shape == (60,) and order.dtype == np.uint8
    assert order[:10].tolist() == [3, 2, 1, 0, 3, 0, 4, 0, 5, 0]
    assert order[-1] == 5 and I.PERIOD*len(order) == I.LENGTH == I.SAVES[-1]
    assert I.WORLDS == ("A", "Discs", "D", "E", "Breakout", "F")
    pairs = Counter(zip([5, *order[:-1]], order, strict=True))
    assert pairs == {(a, b): 2 for a in range(6) for b in range(6) if a != b}


def test_pages_preserve_each_rule_and_do_not_reuse_an_old_f_page():
    first = I.boards(I.SEED, 40)
    pages = I.pages(first)
    np.testing.assert_array_equal(pages[:, 0], first, strict=True)
    for i, shift in enumerate((lambda x: np.roll(x, 1, axis=-1),
                               lambda x: I.cross_data.substitute(x, 1),
                               lambda x: I.E.substitute(x, 1),
                               lambda x: I.F.substitute(x, 1))):
        np.testing.assert_array_equal(shift(pages[i::4]), np.roll(pages[i::4], -1, axis=1))
    first[3] = I.F.substitute(I.boards(I.F.SEED, 1)[0], 6)
    with pytest.raises(ValueError, match="Repeated board"):
        I.validate(I.pages(first))


def test_separate_motion_cursors_and_letter_visit_counters():
    order = np.array([5, 4, 1, 2, 0, 3, 1, 4, 2, 3, 0, 5], np.uint8)
    n = 14
    first = I.boards(I.SEED, 8)
    phase = np.arange(8, dtype=np.uint8) % 7
    images = I.cross_data.render(I.pages(first))
    prefix = np.arange(31*64*64, dtype=np.uint8).reshape(31, 64, 64)
    discs = np.broadcast_to(np.arange(2*n, dtype=np.uint8)[:, None, None], (2*n, 64, 64))
    court, hits = discs+100, np.arange(2*n) % 3 == 1
    frames, record = I.assemble(prefix, order, n, first, phase, images, discs, court, hits)
    labels = np.repeat(order, n)
    np.testing.assert_array_equal(record["labels"], labels, strict=True)
    np.testing.assert_array_equal(frames[:31], prefix, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 1], discs, strict=True)
    np.testing.assert_array_equal(frames[31:][labels == 4], court, strict=True)
    np.testing.assert_array_equal(record["success"][labels == 4], hits, strict=True)
    assert not record["success"][labels != 4].any()
    for visit, board in ((0, 3), (3, 1), (4, 0), (5, 2), (8, 5), (9, 6), (10, 4), (11, 7)):
        t = np.arange(n)
        expected = images[board, (t+phase[board])//7]
        np.testing.assert_array_equal(frames[31+visit*n+t], expected, strict=True)
