import mazecursor as maze
import numpy as np

from paired_contrast import peak, score


def test_ranking_rejects_ties_and_finds_a_dim_cross_even_on_a_goal():
    image = maze.frame((0, 0, 1 << 1))
    x = np.repeat(image[None], 4, 0)
    x[1][image == 168] = 42
    x[2][image == 168] = 37
    x[3, 25:32, 9:16] = image[17:24, 9:16]
    np.testing.assert_array_equal(peak(x), [0, 0, -1, -1])


def test_dim_cursors_fail_the_original_measure_even_if_peak_is_correct():
    start = np.array([[0, 30, 1 << 1]]*4)
    pixels = np.stack([np.stack([maze.frame((maze.move(c, a, w), g, w)) for a in range(5)])
                       for c, g, w in start])
    assert score(start, pixels)['all']['exact'] == 20
    pixels[pixels == 168] = 58
    report = score(start, pixels)
    assert report['all']['exact'] == 0
    assert report['all']['missing_with_right_peak'] == 20
    assert report['changed']['peak_at_origin'] == 0
    assert report['same']['peak_at_origin'] == 16
