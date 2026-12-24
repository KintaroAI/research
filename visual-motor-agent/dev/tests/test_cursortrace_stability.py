import numpy as np

from cursortrace_stability import overlap


def test_equal_totals_can_hide_a_complete_change():
    got = overlap(np.array([[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 1, 0], [1, 1, 0, 0]], bool))
    assert got == dict(gained=[2, 1, 1], lost=[2, 1, 1], retained=[0, 1, 1],
                       late_all=[2], late_any=[1, 2, 3])
