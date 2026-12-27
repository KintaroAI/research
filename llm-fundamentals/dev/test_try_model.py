import unittest

import numpy as np
import torch

import try_model as app


class TryModel(unittest.TestCase):
    def test_row_reset_and_causality(self):
        a = np.array([[2., 1., 5.], [2., 2., 3.]])
        b = np.array([[1., 8., 5.], [1., 2., 3.]])
        p, prior = app.fresh_pair(a, b)
        np.testing.assert_array_equal(prior[:, 0], np.full(2, .5))
        np.testing.assert_allclose(prior[:, 1], (1+254*2/3)/256)
        np.testing.assert_allclose(p[:, 0], -np.log2(.375))
        a[0, 1:] += 10
        q, changed = app.fresh_pair(a, b)
        self.assertEqual(prior[0, 1], changed[0, 1])
        self.assertNotEqual(prior[0, 2], changed[0, 2])
        np.testing.assert_array_equal(p[1], q[1])

    def test_first_seven_answers_still_influence_weights(self):
        a = np.full((2, 128), 2.)
        b = np.full_like(a, 2.)
        a[0, 6] = 1.
        prior = app.fresh_pair(a, b)[1]
        self.assertLess(prior[0, 7], .5)
        self.assertEqual(prior[1, 7], .5)

    def test_mixture_uses_probabilities(self):
        self.assertAlmostEqual(app.mix(1., 3.), -np.log2(.75/2+.25/8))

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            app.fresh_pair(np.zeros(1), np.zeros(1))
        with self.assertRaises(ValueError):
            app.fresh_pair(np.zeros((2, 2)), np.zeros((2, 1)))

    def test_strict_mean_and_probe_gates(self):
        results = {t: dict(mean={k: float(k != 'Mix') for k in app.SCORES}) for t in app.TESTS}
        self.assertTrue(app.decide(results)['every_probe_pass'])
        results['end-G']['mean']['Tree'] = 0.
        decision = app.decide(results)
        self.assertTrue(decision['mean_pass'])
        self.assertFalse(decision['every_probe_pass'])
        self.assertEqual(decision['failures'], [['end-G', 'Tree']])
        results['old-G']['mean']['Mix'] = 3.
        self.assertFalse(app.decide(results)['mean_pass'])

    def test_weight_export(self):
        import base64
        net = app.tiny_experts.Model(200, 0).eval().requires_grad_(False)
        pair = dict(Live=net, Saved=net)
        out = app.bundle(b'SFX1', pair)
        self.assertEqual(out['Live'], out['Saved'])
        raw = np.frombuffer(base64.b64decode(out['Live']), dtype='<f4')
        self.assertEqual(raw.size, 562176)
        self.assertEqual([n for n, _ in out['layout']].count('embed.weight'), 1)
        np.testing.assert_array_equal(raw, torch.cat([x.flatten() for x in net.state_dict().values()]).numpy())
        with self.assertRaises(ValueError):
            app.bundle(b'SFX1', dict(pair, Live=net.double()))

    def test_windows(self):
        rows = np.array([list(b' '+b'a'*128), list(b'c'*129)], dtype=np.uint8)
        windows = app.full.tree_windows(rows)
        self.assertEqual(windows.shape, (242, 9))
        self.assertEqual(windows[0].tolist(), [0]+[1]*8)
        self.assertTrue((windows[120] == 1).all())
        self.assertTrue((windows[121] == 3).all())
