"""Movement timing, controlled interventions and all-or-nothing reads."""
import numpy as np

import eight
import mazecursor as maze
import paired
from pairedvision import compare
from square_world import lights


def example():
    state = np.array([[0, 35, 1 << 6]])
    return paired.branches(dict(starts=state, lights=lights(5, 33)[:, 0][None]))


def test_inserted_and_repeated_commands():
    frames, states, actions = example()
    assert frames.shape == (1, 5, 9, 64, 64)
    np.testing.assert_array_equal(eight.actions(frames[:, :, :8]), actions)
    assert states[0, :, 1, 0].tolist() == [0, 0, 0, 1, 0]
    assert states[0, :, 3, 0].tolist() == [0, 0, 0, 2, 0]
    for branch in range(5):
        for t in range(0, 8, 2):
            old, result, following = frames[0, branch, t:t+3]
            np.testing.assert_array_equal(old[:16], result[:16])
            np.testing.assert_array_equal(result[16:], following[16:])
            if t < 4:
                assert actions[0, branch, t] == branch
        np.testing.assert_array_equal(frames[0, branch, 0, 16:], maze.frame((0, 35, 64))[16:])


def test_missing_cursor_and_wrong_light_separately_fail_pair():
    frames, states, actions = example()
    data = frames[:, :, :8].copy()
    assert compare(data, actions, states)['all_five'] == 1
    data[0, 0, 1, 17:24, 9:16] = 37
    data[0, 2, 0, :16] = data[0, 3, 0, :16]
    counts = compare(data, actions, states)
    assert counts['first'] == 3 and counts['repeat'] == 5 and counts['all_five'] == 0
    assert counts['board'] == counts['command'] == 39 and counts['clip'] == 3
    assert counts['blocked'] == [1, 3]


def test_cross_read_uses_the_real_cursor_with_unchanged_and_dim_frames():
    from pairedvision_contrast import levels
    frames, states, _ = example()
    images = frames[:, :, :8].copy()
    assert (levels(images, states[..., 0]) == 168).all()
    images[0, 0, 1, 17:24, 9:16] = 37
    assert levels(images, states[..., 0])[0, 0, 1] == 37
