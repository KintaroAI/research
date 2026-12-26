import numpy as np

from paired_contacts import counts


def test_separate_edge_wall_move_and_click():
    start = np.tile([0, 35, 1 << 1], (6, 1))
    start[-1, 1] = 0
    pred = start.copy()
    pred[1, 0] = 6
    pred[3, 0] = 1
    report = counts(start, np.array([0, 1, 2, 3, 4, 4]), pred)
    assert report['edge'] == [2, 2] and report['wall'] == [0, 1]
    assert report['missed'] == [1, 1] and report['D'] == report['moved'] == [1, 1]
