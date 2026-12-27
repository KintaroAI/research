import unittest

import numpy as np
import torch

import flexible_routing as f


class TestFlexible(unittest.TestCase):
    def test_choices_and_ties(self):
        costs = np.array([[0.,1.],[.1,.1],[2.,.25],[.5,.25]])
        np.testing.assert_array_equal(f.allowed(costs,.25),
                                      [[1,1,0,0],[1,1,1,1],[0,0,1,1],[1,1,1,1]])
        np.testing.assert_array_equal(f.cutoff(costs), [.1875,.625])

    def test_table(self):
        pair = np.array([list(b'a'*33), list(b'b'*33)])
        table = f.fit_table(pair,np.array([0,1]))
        for cost in table:
            np.testing.assert_allclose(np.exp2(-cost).sum(-2), 1.)
        result = f.table_cost(table,pair)
        np.testing.assert_array_equal(result.argmin(1), [0,1])
        np.testing.assert_allclose(result, result[::-1,::-1])
        self.assertAlmostEqual(result[0,1], np.log2(27))
        with self.assertRaises(AssertionError):
            f.table_cost(table,np.repeat(pair,2,axis=1))

    def test_count_only_requested(self):
        class Recorder:
            def __init__(self):
                self.visits = 0

            def __call__(self, x):
                self.visits += len(x)
                return torch.zeros((*x.shape,256)), None
        nets = [Recorder() for _ in range(4)]
        scores = f.dispatch(nets, torch.zeros((3,33), dtype=torch.long),
                            np.array([[1,1,0,0],[1,1,1,1],[1,1,0,0]],bool))
        self.assertEqual([x.visits for x in nets],[3,3,1,1])
        self.assertEqual(np.isfinite(scores).sum(),8)
