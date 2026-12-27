import unittest

import numpy as np

import access_prior as ap


class TestAccessPrior(unittest.TestCase):
    def test_first_prediction_precedes_update(self):
        # Weights before seeing this outcome give it 1/4*1/2 + 1/2*1/4 + 1/4*1/8.
        bits = np.array([[1., 2., 3.]])
        mix = -np.log2(9/32)
        posterior = np.array([4/9, 4/9, 1/9])
        transition = np.full((3, 3), 1/512)
        np.fill_diagonal(transition, 255/256)
        predicted = posterior @ transition
        for diffuse in (False, True):
            score, prior = ap.route(bits, diffuse=diffuse)
            expected = predicted if not diffuse else 31/32*predicted + np.array(ap.PRIOR)/32
            self.assertAlmostEqual(score[0], mix)
            np.testing.assert_allclose(prior, expected, atol=1e-14, rtol=0)

    def test_same_as_f99(self):
        bits = np.tile([[1., 3., 9.], [4., 4., 2.], [9., 4., 5.]], (64, 1))
        losses, prior = ap.route(bits)
        reference, expected = ap.bs.route(*bits.T)
        np.testing.assert_allclose(losses, reference, atol=1e-12, rtol=0)
        np.testing.assert_allclose(prior, expected, atol=1e-12, rtol=0)

    def test_no_chaining_or_reset_in_deployed_rules(self):
        online = np.tile([12., 8., 1.], (512, 1))
        G = np.tile([1., 4., 12.], (32, 128, 1))
        H = np.tile(online[:128], (32, 1, 1))
        records = ap.compare(online, G, H)
        reset = records['reset']
        self.assertEqual(reset['prior'], ap.PRIOR)
        self.assertEqual(reset['online'], records['carry']['online'])
        self.assertLess(reset['G'][0], records['carry']['G'][0])
        self.assertGreater(reset['H'][0], records['carry']['H'][0])
        for rule, record in records.items():
            for name, passage in [('G', G[0]), ('H', H[0])]:
                if rule == 'reset':
                    tail = ap.route(passage)[0]
                else:
                    full = ap.route(np.vstack([online, passage]), diffuse=rule == 'diffuse')[0]
                    self.assertAlmostEqual(record['online'], full[:512].mean())
                    tail = full[512:]
                np.testing.assert_allclose(record[name], [tail[:i].mean() for i in (8, 32, 64, 128)])
                np.testing.assert_allclose(record[name+'_each'], np.full(32, tail.mean()))

    def test_nonfinite_or_invalid_costs_stop(self):
        for invalid in (np.inf, np.nan, -1.):
            with self.assertRaises(AssertionError):
                ap.route(np.array([[invalid, 1., 1.]]))


if __name__ == '__main__':
    unittest.main()
