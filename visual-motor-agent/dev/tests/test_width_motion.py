import numpy as np
from width_motion import assignment, displacement, wrap


def test_follow_food_through_walls():
    y, x = np.indices((64, 64))
    clips = np.full((2, 4, 64, 64), 21, np.uint8)
    for tick in range(4):
        for a, b in ((62.5 + tick, 12.5), (30.5, 41.5 - tick)):
            inside = wrap(x + 0.5 - a) ** 2 + wrap(y + 0.5 - b) ** 2 <= 9.5**2
            clips[0, tick, inside] = 94
    clips[1] = clips[0, ::-1]
    first, move = displacement(clips)
    order = first[..., 1].argsort(axis=1)
    moves = move[np.arange(2)[:, None], order]
    np.testing.assert_allclose(moves, [[[3, 0], [0, -3]], [[-3, 0], [0, 3]]])


def test_pair_before_scoring():
    a = np.array([[[1, 63], [36, 27]], [[36, 27], [1, 63]]], float)
    b = np.array([[[63, 2], [35, 27]]] * 2, float)
    np.testing.assert_equal(assignment(a, b), [False, True])
