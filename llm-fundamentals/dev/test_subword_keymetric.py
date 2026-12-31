"""CPU controls for the G0 origin and date metric comparison."""
import unittest
import numpy as np

from reindex_panel import N, H, M, B, Q, rotations
from reindex_read import STRIDE
import keymetric_rank as geom
import keymetric_score as prices
import keymetric_tests as tests


class KeyMetricTests(unittest.TestCase):
    def test_whitening(self):
        geom.controls()

    def test_decisions(self):
        tests.controls()

    def test_bootstrap(self):
        x = np.arange(N)/N
        out = tests.bootstrap(dict(row=x, rev=-x, bank=(x >= .5).astype('f8')))
        self.assertTrue(np.allclose(out['row']['bounds'], -np.array(out['rev']['bounds'])[::-1]))
        self.assertEqual(out['bank']['bounds'], [.5, .5])

    def test_catalogue(self):
        a = dict(vocab=np.array([[1, 2], [3, 4]], '<u2'), records=np.array([[0, 1]]),
                 source=np.array([[1, 2], [3, 4]], '<u2'), G0Read=np.array([[1, 3], [1, 2]], '<u2'))
        prices.catalogue(a)
        np.testing.assert_array_equal(a['Extra'], [2, 0])

    def test_age(self):
        loc = np.r_[np.arange(Q), np.arange(Q)+B]
        a = dict(age=rotations(loc), records=np.broadcast_to(np.arange(7)[:, None], (7, M)),
                 Extra=np.full(M, 10))
        target = np.broadcast_to(loc, (H, N))
        labels, dates = prices.codes(a, 'Mixed', target)
        np.testing.assert_array_equal(labels % STRIDE, dates+1)
        np.testing.assert_array_equal(dates, np.broadcast_to(np.arange(H)[:, None], (H, N)))
        off = np.stack([target, np.roll(target, -1, 1)], -1)
        mixed, _ = prices.codes(a, 'Mixed', off)
        np.testing.assert_array_equal(mixed[:, :, 0], labels)
        np.testing.assert_array_equal(mixed[:, :, 1] % STRIDE, (dates+1) % H+1)
        single, _ = prices.codes(a, 'Single', off)
        np.testing.assert_array_equal(single[:, :, 1], labels)
        for name, expected in [('Literal', 0), ('Unchanged', 10)]:
            ids, _ = prices.codes(a, 'SinglePresent'+name, off[:1])
            self.assertTrue((ids % STRIDE == expected).all())


if __name__ == '__main__':
    unittest.main()
