import numpy as np

from wancursor_confusion import diagnose


def test_losing_the_real_wall_and_drawing_two_extras_is_one_wrong_frame():
    y = np.zeros((1, 3, 36), int)
    y[..., :3] = [1, 2, 4]
    z = y.copy()
    z[0, 0, :3] = [4, 4, 0]
    z[0, 1, -1] = 5
    result = diagnose(y, z)
    assert result['extra'] == result['missed'] == result['exact'] == 1
    assert result['matrix'][1][4] == result['matrix'][2][4] == result['matrix'][4][0] == 1
