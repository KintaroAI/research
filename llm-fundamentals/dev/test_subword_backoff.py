"""F436. Exercise the cutoff, normalization, updates, work, grouping and verdicts on CPU."""
import unittest

import numpy as np

import backoff_probe as f


class TestBackoff(unittest.TestCase):
    def test_causality(self):
        rng = np.random.default_rng(4362)
        f.controls(rng.random((32, 32)), rng.random((32, 32)), np.arange(32) % 2 == 1)

    def test_opposite_evidence(self):
        a = np.array([[1., 5.], [5., 1.]])
        b = a[::-1]
        keep = np.array([True, True])
        _, fixed, _ = f.read(a, b, keep, 'Fixed')
        cost, soft, _ = f.read(a, b, keep, 'Soft')
        np.testing.assert_allclose(fixed, .75)
        np.testing.assert_allclose(soft, [[.75, 3/19], [.75, 48/49]])
        np.testing.assert_allclose(cost.sum(1), [6., 6.])

    def test_reads(self):
        test = np.zeros((2, 32))
        keep = np.array([False, True])
        for rule in f.POLICIES:
            actual = f.read(test, test, keep, rule)[2]
            expected = [823, 887] if rule in ('Hard', 'Strict') else [950, 950]
            np.testing.assert_array_equal(actual, expected)

    def test_gate(self):
        x = np.arange(2048, dtype='f8')[::-1]
        q = f.limits(x)
        self.assertEqual(q['Hard'], 1945)
        self.assertEqual(q['Strict'], 2027)
        x[:100] = x[100]
        self.assertFalse(np.any(x > f.limits(x)['Strict']))

    def test_strata(self):
        a = np.tile([0, 3], 8).astype('f8')
        a[8:] += 8
        ci = f.bootstrap({'a': a, 'zero': a-a}, 4361)
        self.assertEqual(ci['a']['bounds'], [5.5, 5.5])
        self.assertEqual(ci['zero']['bounds'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
