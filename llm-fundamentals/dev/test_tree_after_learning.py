import unittest

import numpy as np
import torch

import tree_after_learning as tl


class TreeControls(unittest.TestCase):
    def test_window_boundaries(self):
        rows = np.array([list(b'a'*129), list(b'b'*129)], np.uint8)
        windows = tl.tree_windows(rows)
        self.assertEqual(windows.shape, (242, 9))
        np.testing.assert_array_equal(windows[:121], np.ones((121, 9)))
        np.testing.assert_array_equal(windows[121:], np.full((121, 9), 2))

    def test_joint_coverage(self):
        rows = np.random.default_rng(2754).choice(list(tl.sn.ALPHABET), size=(4, 129)).astype(np.uint8)
        np.testing.assert_array_equal(tl.tree_windows(rows),
                                      np.vstack([tl.sn.samples(row.tobytes()) for row in rows]))
        class Uniform:
            def __call__(self, inputs):
                return (torch.zeros((*inputs.shape, 256)), )
        full, cond = tl.evaluate(Uniform(), rows)
        self.assertEqual(full.shape, (4, 128))
        np.testing.assert_allclose(full, 8.)
        np.testing.assert_allclose(cond, np.log2(27))

    def test_no_neural_peek(self):
        model = tl.te.Model(200, 0).eval()
        a = np.asarray([list(b'a'*129), list(b'z'*129)], dtype=np.uint8)
        b = a.copy()
        b[0, 33:] = 98
        for x, y in zip(tl.evaluate(model, a), tl.evaluate(model, b)):
            np.testing.assert_array_equal(x[0, :32], y[0, :32])
            np.testing.assert_array_equal(x[1], y[1])

    def test_full_history_before_mask(self):
        vals = dict(Live=np.full((2,128), 3.), Saved=np.full((2,128), 3.))
        vals['Live'][0, 0] = 1.
        vals['Live'][0, -1] = 1.
        merged = tl.route(vals)
        self.assertEqual(merged['Prior'][0, 0], .5)
        self.assertLess(merged['Prior'][0, 7], .5)
        self.assertLess(merged['Prior'][1, 0], .5)
        vals['Live'][1, 7:] = 100.
        newer = tl.route(vals)
        self.assertEqual(merged['Prior'][1, 7], newer['Prior'][1, 7])
        self.assertGreater(newer['Prior'][1, 8], merged['Prior'][1, 8])

    def test_mixture(self):
        x = np.arange(1, 129, dtype=np.float64).reshape(1, 128)/10
        data = tl.route(dict(Single=x, Live=x*2, Saved=x*.7))
        tree = np.full((1,121), 3.)
        d = tl.combine(tree, data)
        for k in ('Single', 'Pair'):
            np.testing.assert_array_equal(d[k], data[k][:,7:])
            np.testing.assert_allclose(d['Tree'+k], -np.log2(.75/8 + .25*np.exp2(-d[k])))

    def test_gates(self):
        def example():
            return dict(matched=dict(Tree=2., TreeSingle=1.9, TreePair=1.88))
        orders = {k:dict(probes={t:example() for t in tl.PROBES}) for k in tl.ORDERS}
        self.assertTrue(all(x['passed'] for x in tl.judge(orders).values()))
        orders['GS']['probes']['end-S']['matched']['TreePair'] = 1.921
        scores = tl.judge(orders)
        self.assertFalse(scores['extra']['passed'])
        self.assertTrue(scores['two']['passed'])
        self.assertTrue(scores['one']['passed'])
        for probe in orders['SG']['probes'].values():
            probe['matched']['TreeSingle'] = 1.99
        self.assertFalse(tl.judge(orders)['one']['passed'])


if __name__ == '__main__':
    unittest.main()
