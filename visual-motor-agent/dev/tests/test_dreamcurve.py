"""Regression cases for the open-loop retention test and diagnostic counts."""
import numpy as np
import pytest

import dreamcurve as run
from dreamcurve_signals import first_claim, agreement
from longdream_scores import outcomes


def test_commands_retrace_each_displacement():
    moves = np.array([[0, 0, 2, 3, 1, 2, 3, 0, 0]], np.int8)
    original = moves.copy()
    route = run.retrace(moves)
    assert route.shape == (1, 32) and route.dtype == np.int8
    np.testing.assert_array_equal(route[0, :8], moves[0, :8])
    np.testing.assert_array_equal(route[0, 8:16], [1, 2, 3, 0, 2, 3, 1, 1])
    np.testing.assert_array_equal(route[:, :16], route[:, 16:])
    np.testing.assert_array_equal(moves, original)
    moves[0, 4] = 4
    with pytest.raises(ValueError):
        run.retrace(moves)


def test_fixed_script_first_error_survives_a_corrected_board():
    import mazecursor as maze
    start = np.array([[0, 7, 0]], np.int64)
    moves = np.tile(np.array([[3, 2]], np.int8), 16)
    frames = np.stack([maze.frame((1-i%2, 7, 0)) for i in range(32)])[None]
    frames[0, 1] = frames[0, 0]
    report = run.summarize(start, dict(actions=moves, **outcomes(start, moves, frames)))
    assert report['horizon']['1']['prefix'] == 1
    assert report['horizon']['2']['prefix'] == 0
    assert report['horizon']['32']['prefix'] == 0 and report['horizon']['32']['exact'] == 1


def test_first_claims_are_unique_and_use_the_pre_click_board():
    starts = np.array([[2, 3, 0], [1, 1, 0], [2, 4, 0], [3, 4, 0]])
    actions = np.array([[1, 4, 4], [4, -1, -1], [2, 4, 4], [4, 1, 4]])
    decoded = np.zeros((4, 3, 3), np.int64)
    decoded[2, :, 0:2] = -1
    result = first_claim(starts, actions, decoded, np.array([0, 1, 0, 3]))
    assert result == dict(claims=3, true=2, false=1, recovered=0, false_mazes=[1])


def test_agreeing_does_not_imply_correct():
    truth = np.tile([2, 3, 0], (4, 2, 1))
    a = truth.copy()
    a[0, 0, 0] = -1   # common unreadable image
    a[1, 0, 0] = 1    # common but incorrect
    b = a.copy()
    b[2, 1, 2] = 8    # different walls
    counts = agreement(a, b, truth, horizons=(1, 2))
    assert counts['1']['agree'] == dict(kept=3, correct=2)
    assert counts['2']['agree'] == dict(kept=2, correct=1)
    assert counts['2']['Student'] == dict(kept=3, correct=2)
