"""The dreaming model has only its own feedback and the current command strip."""
import hashlib

import numpy as np

import mazecursor as maze
from midream import directions, imagine


def test_all_directions_and_paired_draws():
    a = directions(10)
    np.testing.assert_array_equal(a, directions(10))
    assert a.dtype == np.int8 and a.shape == (40, 4)
    np.testing.assert_array_equal(a[:, 0], np.tile(np.arange(4), 10))
    assert set(a[:, 1:].flatten()) == set(range(4))


def test_raw_feedback_is_retained_even_if_unreadable():
    lamp = np.full((8, 8), 197, np.uint8)
    state = (1, 28, 8)
    real = maze.frame(state)
    roots = dict(lamp=lamp[None], history=np.tile(real, (1, 24, 1, 1)), actions=directions(1))
    expected = roots['history'].repeat(4, axis=0)
    index = []
    hashes = hashlib.sha256()

    def forecast(issued):
        nonlocal expected
        t = len(index)
        a = roots['actions'][:, t]
        new = expected[:, -1].copy()
        for i, cmd in enumerate(a):
            new[i, :16] = maze.frame(state, cmd, lamp)[:16]
        np.testing.assert_array_equal(issued[:, :-1], expected[:, 1:])
        np.testing.assert_array_equal(issued[:, -1], new)
        hashes.update(issued)
        result = np.full_like(new, t*11)
        feedback = result.copy()
        feedback[:, :16] = new[:, :16]
        expected = np.concatenate((issued[:, 1:], feedback[:, None]), axis=1)
        index.append(t)
        return result

    rows = imagine(roots, forecast)
    assert index == [0, 1, 2, 3] and rows['history_sha256'] == hashes.hexdigest()
    np.testing.assert_array_equal(rows['results'][0, :, 5, 9], [0, 11, 22, 33])
    np.testing.assert_array_equal(roots['history'], np.tile(real, (1, 24, 1, 1)))
