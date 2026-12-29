"""Hand-calculated checks for the independent F142 verifier."""
import unittest

import numpy as np

from verify_reentry import online, routes


class Verification(unittest.TestCase):
    def test_each_reentry_uses_most_recent_solo(self):
        route = np.array([[2, 1, 2, 2, 0, 2, 1]])
        raw = -np.log(np.tile([.8, .2], (*route.shape, 1)))
        loss, work, calls = online(raw, route, .9)
        # The second joint span opens with reader one favoured. The next
        # prediction uses its posterior, then the final span favours zero.
        expected = [.5, .2, .26, (.1*.8**2 + .9*.2**2)/.26, .8, .74, .2]
        np.testing.assert_allclose(np.exp2(-loss[0]), expected, rtol=1e-14)
        self.assertEqual(work[0], 38 + 39)
        self.assertEqual(calls[0], 3)

    def test_late_first_call_and_cache_catch_up(self):
        route = np.array([[1, 1, 2, 2, 1], [0, 0, 0, 0, 0]])
        raw = -np.log(np.tile([.8, .2], (*route.shape, 1)))
        loss, work, calls = online(raw, route, .9)
        np.testing.assert_allclose(np.exp2(-loss[0]), [.2, .2, .5, .68, .2])
        np.testing.assert_allclose(np.exp2(-loss[1]), .8)
        np.testing.assert_array_equal(work, [36 + 37, 37])
        np.testing.assert_array_equal(calls, [1, 0])

    def test_no_prior_in_release_evidence(self):
        opening = np.broadcast_to(np.arange(64)[:, None, None]/100, (64, 128, 2))
        raw = np.full((1, 128, 2), [.1, .6])
        raw[:, 32] = [.1, 6.1]  # Reader zero wins and passes eight bits.
        raw[:, 33:49] = [1.3, 2.7]
        raw[:, 49:51] = [.1, 4.1]  # Four nats require one more observation.
        route = routes(raw, opening, 1, (0., 0.))
        np.testing.assert_array_equal(route[0, 2, :20], [2, *([0]*16), 2, 2, 0])
        np.testing.assert_array_equal(route[0, 1, 1:], 0)


if __name__ == '__main__':
    unittest.main()
