"""Focused ts-00035 tests with synthetic vectors, counts and pixels."""
import unittest
import numpy as np
from hard_motion import (allow_larger, counts, decisions, encode, forecast, gates,
                         observe, visible_targets)


class TestHardMotion(unittest.TestCase):
    def test_angular_margin(self):
        def directions(angles):
            a = np.deg2rad(angles)
            return np.column_stack((np.cos(a), np.sin(a)))[None, :, :]

        tests = directions([0, 1.99, 2.01, -2.01])
        d = decisions(tests, directions([350, 10]))
        np.testing.assert_allclose(d["margin"][0], [0, 3.98, 4.02, 4.02], atol=1e-10)
        np.testing.assert_equal(d["keep"][0], [False, False, True, True])
        np.testing.assert_equal(d["hard_gain"][0, 1:, 0], [0, 0, 1])

    def test_tie_and_undefined(self):
        x = np.array([[[1., 1.], [0., 0.]]])
        d = decisions(x, np.eye(2)[None])
        np.testing.assert_equal(d["hard_gain"][0], [[1, 0], [1, 0]])
        self.assertTrue(d["tie"].all())
        self.assertFalse(d["keep"].any())
        local = np.array([[[0., 0.], [0., 1.]]])
        self.assertFalse(decisions(x, local)["keep"].any())

    def test_no_future_and_reversal(self):
        w = np.zeros((2, 81))
        w[0, [41, 39]] = [1, -1]
        p = np.zeros((1, 2, 2, 24, 24), np.uint8)
        p[0, 0, 0, 5, 4] = p[0, 1, 0, 5, 6] = 200
        p[0, :, 1, 5, 5] = 200
        observed = observe(p, w)
        out = forecast(p, observed, w)
        self.assertTrue(out["keep"].all())
        np.testing.assert_allclose(out["hard"][0, :, 0], [6.5, 28.5])
        np.testing.assert_allclose(out["reverse"][0], out["hard"][0, ::-1])
        np.testing.assert_allclose(out["hard"][1, :, 0], [30.5, 4.5])
        with self.assertRaises(ValueError):
            observe(np.repeat(p, 2, axis=2), w)
        with self.assertRaises(ValueError):
            encode(p[:, :, :1], w)

    def test_intent_and_visibility(self):
        angle = np.array([[350., 5.]])
        np.testing.assert_equal(visible_targets(angle, np.array([[358, 356]])), [[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            visible_targets(angle, np.array([[357.5, 356]]))
        truth = np.array([[[0, 0], [10, 0]]])
        xy = np.array([[[1, 0], [11, 0]]])
        k, v = np.array([[0, 1]]), np.array([[1, 0]])
        s = counts(xy, truth, k, v, np.array([[True, False]]))
        self.assertEqual(s["intended"], dict(hits=1, paired=0, conditional=1))
        self.assertEqual(s["visible"]["hits"], 0)
        self.assertEqual(s["coverage"], .5)
        self.assertIsNone(counts(xy, truth, k, v, np.array([[False, False]]))["intended"]["conditional"])

    def test_thresholds(self):
        row = dict(scenes=100, requests=200, refuse=dict(accepted=180),
                   hard=dict(intended=dict(paired=95)))
        clean = {"15": row, "30": row}
        q = {str(i): clean for i in (0, 2, -2)}
        mid = {"15": dict(requests=100, refused=80)}
        self.assertTrue(all(gates(q, mid)["15"].values()))
        self.assertFalse(allow_larger(clean))
        row["hard"]["intended"]["paired"] = 96
        self.assertTrue(allow_larger(clean))
        row["refuse"]["accepted"] = 179
        mid["15"]["refused"] = 79
        self.assertFalse(gates(q, mid)["15"]["midpoint"])
        self.assertFalse(gates(q, mid)["15"]["coverage"])


if __name__ == "__main__":
    unittest.main()
