"""F101 routing invariants and an isolated synthetic optimizer step."""
from pathlib import Path
import os
import unittest

import numpy as np
import torch

import frozen_tree as ft


class TestTree(unittest.TestCase):
    def test_tie_and_causality(self):
        cost = np.zeros((3,128,4))
        cost[0,32:,0] = 500
        cost[1,31,:3] = 1
        cost[2,0,0] = 1
        np.testing.assert_array_equal(ft.select(cost), [0,3,1])

    @classmethod
    def setUpClass(cls):
        ft.te.configure()
        base = Path(os.environ.get('F64_BASE', '~/data/research/llm-fundamentals/exp_00064')).expanduser()
        cls.state = ft.original(base, 'SG')

    def test_shift(self):
        models = ft.competitors(self.state, 'tree')
        self.assertEqual(ft.eb.fingerprints(models),
                         ft.eb.fingerprints(ft.competitors(self.state, 'flat')))
        for j in (0,1):
            a,b = models[0][2*j:2*j+2]
            for key,x in a.state_dict().items():
                y = b.state_dict()[key]
                z = self.state[j]['model'][key]
                torch.testing.assert_close((x+y)/2,z,atol=1e-7,rtol=1e-6)
                self.assertAlmostEqual(float((x-z).norm()/z.norm()), ft.SHIFT, places=6)

    def test_one_winner(self):
        models = ft.competitors(self.state, 'twins')
        before = ft.eb.fingerprints(models)
        row = torch.arange(129,device='cuda')%26 + 97
        loss, winner = ft.tick(models, row, 1)
        np.testing.assert_array_equal(loss[:,0], loss[:,1])
        self.assertEqual(winner, 2)
        after = ft.eb.fingerprints(models)
        for key in before:
            self.assertEqual([i for i in range(4) if before[key][i]!=after[key][i]], [2])

    def test_model_suffix_cannot_change_prefix(self):
        nets = ft.competitors(self.state, 'pair')[0]
        rows = (torch.arange(129,device='cuda')%26 + 97).repeat(2,1)
        rows[1,33:] = 32
        losses = ft.inspect(nets, rows)
        np.testing.assert_array_equal(losses[0,:32], losses[1,:32])
        self.assertFalse(np.array_equal(losses[0,32:], losses[1,32:]))


class TestScore(unittest.TestCase):
    def test_shuffle(self):
        from itertools import permutations
        from tree_score import against_sibling
        scores = np.array([[1., 3.], [4., 1.], [2., 3.]])
        routes = np.array([0,1,0])
        got = against_sibling(scores, routes, [20,10], 0)
        def mean(x):
            return scores[np.arange(3), x].mean()
        self.assertAlmostEqual(got['shuffle_gain'],
                               np.mean([mean(x) for x in permutations(routes)]) - mean(routes))
        self.assertAlmostEqual(got['single_gain'], 1.)
        self.assertEqual(got['own_gain'], [1.5,3.])
        self.assertTrue(got['distinct'])

    def test_idle(self):
        from tree_score import against_sibling
        got = against_sibling(np.ones((4,4)), np.full(4,2), [0,0,4,0], 1)
        self.assertIsNone(got['own_gain'][1])
        self.assertFalse(got['distinct'])
        self.assertEqual(got['shuffle_gain'], 0.)
