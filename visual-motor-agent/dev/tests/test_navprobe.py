import numpy as np

from navprobe import table, moves, compare, credit, ranks


def test_tie_credit():
    legal = np.array([[False, True, True, True]])
    good = np.array([[False, True, False, False]])
    assert credit(legal, good, np.array([[0, 2, 3, 2]]))[0] == .5
    np.testing.assert_array_equal(ranks(np.array([2, 1, 2])), [2., .5, 2.])


def test_forced_detour_and_control():
    row = table(np.array([[1, 5, (1 << 3) | (1 << 7) | (1 << 8)]]))
    _, _, city, groups = moves(row)
    assert groups['detour'][1]
    scores = compare(row, dict(oracle=row['truth'], manhattan=city))
    assert scores['detour']['oracle'] == 1 and scores['detour']['manhattan'] == 0
