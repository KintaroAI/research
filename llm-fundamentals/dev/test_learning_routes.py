"""F107. Synthetic known losses and a single-update comparison with F101."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

import frozen_tree as ft
import learning_routes as run
import learning_score as score


class TestScoring(unittest.TestCase):
    def test_route_uses_only_prefix(self):
        losses = np.zeros((2, 128, 4))
        losses[:, 32:, 0] = 7*np.log(2)
        losses[1, 31, :3] = 1
        losses[1, 32:, 3] = np.log(2)
        who, bpc = score.route(losses, True)
        np.testing.assert_array_equal(who, [0,3])
        np.testing.assert_allclose(bpc, [7,1])

    def test_decomposition(self):
        raw = np.zeros((2560, 128, 4))
        raw[:, :32, :2] = 1
        raw[:, 32:, :2] = 4*np.log(2)
        raw[:, 32:, 2:] = 2*np.log(2)
        trained = raw.copy()
        trained[:, 32:] += np.log(2)
        test = dict(Free=raw, Table=trained, Lag=raw)
        result = score.cross(test, [True,True,False,False], {'end-S':2,'end-G':1}, False)
        for k, expected in [('total',3), ('training',1), ('access',2)]:
            self.assertAlmostEqual(result['effects'][k]['new'], expected)
        self.assertEqual(result['matrix']['Table']['access']['new']['worse'], 2048)
        self.assertAlmostEqual(result['retention']['Table']['Table']['end-G'], 4)

    def test_lag(self):
        cost = np.array([[0,0], [1,2], [1,0], [1.5,1.]])
        expected = [[1,1,1,1], [1,1,0,0], [0,0,1,1], [1,1,1,1]]
        np.testing.assert_array_equal(score.allowed(cost, .5, 'Table'), expected)
        lag = [[1,1,0,0], [1,1,1,1], [0,0,1,1], [0,0,1,1]]
        np.testing.assert_array_equal(score.allowed(cost, .5, 'Lag'), lag)

    def test_interval_pairs(self):
        values = np.repeat([1.,-1.,2.,-2.], 512)
        self.assertEqual(score.intervals(dict(x=values)), dict(x=[0.,0.]))


class TestLearning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run.te.configure()
        source = Path(os.environ['TREE'])/'SG'/'tree.pt'
        cls.state = torch.load(source, map_location='cpu', weights_only=True)
        cls.row = torch.arange(129, device='cuda') % 26 + 97

    def test_one_update(self):
        models = run.eb.returns.restore(self.state, 2701)
        before = run.eb.fingerprints(models)
        winner, cost = run.compete(models[0], self.row[:33], range(2,4))
        self.assertTrue(np.isinf(cost[:2]).all())
        self.assertEqual(run.eb.fingerprints(models), before)
        observed = run.update(models, winner, self.row)
        after = run.eb.fingerprints(models)
        for key in before:
            self.assertEqual([i for i in range(4) if before[key][i] != after[key][i]], [winner])
        reference = run.eb.returns.restore(self.state, 2701)
        scores, selected = ft.tick(reference, self.row, root=1)
        self.assertEqual(winner, selected)
        np.testing.assert_array_equal(observed, scores[:, winner-2])
        self.assertEqual(after, run.eb.fingerprints(reference))

    def test_conditional_calls(self):
        models = run.eb.returns.restore(self.state, 2701)
        inputs = []
        for j, net in enumerate(models[0]):
            def remember(module, args, idx=j):
                inputs.append((idx, tuple(args[0].shape)))
            net.register_forward_pre_hook(remember)
        nets = [models[0][0]]*4
        winner, _ = run.compete(nets, self.row[:33], range(2,4))
        self.assertEqual(winner, 2)
        self.assertEqual(inputs, [(0, (1,32)), (0, (1,32))])
        inputs.clear()
        winner, _ = run.compete(models[0], self.row[:33], range(2))
        run.update(models, winner, self.row)
        self.assertEqual(inputs, [(0,(1,32)), (1,(1,32)), (winner,(1,128))])

    def test_live_ties_and_lag(self):
        prefix = np.full(33, 97, np.uint8)
        bi, tri = np.zeros((27,27,2)), np.zeros((27,27,27,2))
        selector = ((bi, tri), 0.)
        active, flag = run.choose_pair('Lag', prefix, selector, False)
        self.assertEqual(active, range(2))
        self.assertTrue(flag)
        bi[:, :, 0] = 1.
        active, flag = run.choose_pair('Lag', prefix, selector, flag)
        self.assertEqual(active, range(4))
        self.assertFalse(flag)
        self.assertEqual(run.choose_pair('Table', prefix, selector, flag)[0], range(2,4))


if __name__ == '__main__':
    unittest.main()
