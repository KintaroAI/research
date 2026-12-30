"""F437. Test the new row geometry and reuse of the reading rules."""
import unittest

import numpy as np
import backoff_probe as calc
import backtest_probe as panel


class TestBacktest(unittest.TestCase):
    def test_ties(self):
        rows = np.arange(8)[::-1][None, :]
        price = np.zeros((1, 8, 32, 2))
        choice, margin = panel.winner(rows, price)
        self.assertEqual(choice.item(), 7)
        self.assertEqual(margin.item(), 0.)
        price[:, 4, 0, 1] += np.log(2.)
        choice, margin = panel.winner(rows, price)
        self.assertEqual(choice.item(), 3)
        self.assertAlmostEqual(margin.item(), 1.)

    def test_banks(self):
        rng = np.random.default_rng(4372)
        q, k = rng.random((1536, 2, 5)), rng.random((2048, 4, 5))
        query = np.zeros((1536, 32), dtype='i4')
        records = np.ones((2048, 64), dtype='i4')
        for absent in (False, True):
            lists = panel.rank(query, q, records, k, np.ones(2, bool), absent)
            start = 1024*((np.arange(1536)//768) ^ absent)
            np.testing.assert_array_equal(lists['Lexical'], start[:, None]+np.arange(8))
            for key, candidate in lists.items():
                self.assertTrue(np.all(candidate//1024 == start[:, None]//1024))
                self.assertTrue(np.all(np.diff(np.sort(candidate, axis=1), axis=1) > 0))
            np.testing.assert_array_equal(lists['Mixed'][:, :6], lists['Lexical'][:, :6])

    def test_date_groups(self):
        x = np.repeat([5., 2.], 768)+np.tile([2., 0.], 768)
        self.assertEqual(calc.bootstrap({'v': x}, 4372)['v']['bounds'], [4.5, 4.5])

    def test_rules(self):
        p = np.random.default_rng(4373)
        calc.controls(p.random((32, 32)), p.random((32, 32)), p.random(32) > .5)


if __name__ == '__main__':
    unittest.main()
