"""Task 492. Cue locality and paired retention including blocked commands."""
import numpy as np

import navswitch as exp


def test_marked():
    state = (11, 4, 1 << 13)
    original = exp.base.game.frame(state)
    expected = original.copy()
    expected[4:12, 28:36] = expected[4:12, 38:46] = 225
    np.testing.assert_array_equal(exp.marked(state), expected)
    np.testing.assert_array_equal(exp.base.game.frame(state), original)


def test_both_requires_the_same_command():
    states = np.array([[0, 1, 0], [1, 1, 0], [2, 1, 0]])
    data = dict(states=states, next=np.array([[0, 0, 0, 1], [1, 1, 0, 2], [2, 2, 2, 2]]))
    a = states[exp.controls(data, 'A')]
    b = states[exp.controls(data, 'B')]
    np.testing.assert_array_equal(b[0, :, 0], [0, 0, 1, 0])
    a[0, 2] = b[0, 2]
    b[0, 3] = a[0, 3]
    readings = dict(A=states.copy(), B=states.copy())
    readings['B'][2] = -1
    score = exp.movement(data, dict(A=a, B=b), readings)
    assert score['n'] == 4 and score['both'] == 2
    assert score['A']['conflict'] == score['B']['conflict'] == 3
    assert score['B']['ceiling'] == 2
    assert score['A'] == dict(ceiling=3, correct=11, horizontal=5, vertical=6, conflict=3)
