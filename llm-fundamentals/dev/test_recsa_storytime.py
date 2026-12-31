"""F495. Deterministic CPU controls before the GPU comparison."""
import unittest

import numpy as np

from storytime_panel import N, frame
from storytime_result import ORDERS, checks, compare, draws, judge, metrics, preferences


def thresholds():
    assert judge(10, 3, .001) == 'success'
    assert judge(10, 3, 0.) == 'inconclusive'
    assert judge(9, 8, 1.) == judge(11, 2, .002) == 'negative'
    v = np.array([[[0, 0], [0, 1]], [[1, 0], [2, 4]], [[1, 2], [4, 2]]])
    w, influence = preferences(v)
    np.testing.assert_array_equal(w, [False, True, False])
    np.testing.assert_array_equal(influence, [.5, 1.5, -1.5])


class Story(unittest.TestCase):
    def test_cutoffs(self):
        thresholds()

    def test_gender(self):
        for i in range(8):
            intro, start, end, pronoun = frame(i)
            noun = 'girl' if i < 4 else 'boy'
            assert all(noun in text for text in (intro, start, end))
            assert intro.endswith('The teacher smiled at')
            assert intro.count('teacher') == 2
            assert 'mother had told '+pronoun in intro

    def test_paired(self):
        ix = draws()
        np.testing.assert_array_equal(ix % 8, np.tile(np.arange(8), (5000, 8)))
        x = np.arange(N) % 8 < 3
        scores = np.zeros((N, 2, 2))
        scores[x] = np.eye(2)
        assert metrics(scores)['groups'] == [8, 8, 8, 0, 0, 0, 0, 0]
        assert compare(x, ~x, ix) == dict(gained=24, lost=40, rate=-.25, bounds=[-.25, -.25])

    def test_qualified(self):
        controls = {k: dict(Near=dict(wins=16), Short=dict(wins=0),
                            Blind=dict(wins=0, unchanged=N)) for k in ORDERS}
        for arm in ('LocalLong', 'LearnedLong'):
            controls[arm]['Near']['wins'] = 32
            controls[arm]['Short']['wins'] = 16
            assert checks(controls)['global_anchor'] == (arm != 'LocalLong')
        assert all(checks(controls).values())
        controls['TreeFirstLong']['Near']['wins'] = 15
        controls['DenseLong']['Blind']['unchanged'] = 1
        assert not checks(controls)['blind'] and not checks(controls)['all_near']


if __name__ == '__main__':
    unittest.main()
