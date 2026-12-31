"""F527. Analytical optima, easy-to-misassign rows, timing and threshold tests."""
import unittest

import numpy as np
import torch

import recsa_assignment_rules as rules
import recsa_assignment_stats as stats

close = np.testing.assert_allclose
eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_simplex(self):
        # Six observations favor Recent, three prefer the winner and one
        # the runner-up. The small common likelihood gives an interior optimum.
        p = np.eye(3)[np.repeat(np.arange(3), [6, 3, 1])]+.01
        w, d = rules.optimum(p, 'Three')
        close(w, np.array([.6, .3, .1])*1.03-.01)
        close(d, 0., atol=1.e-10)
        close(rules.optimum(p, 'Two')[0], [1.02*2/3-.01, 1.02/3-.01, 0.])
        for v, expected in [([1., .3, .1], [1., 0., 0.]),
                            ([.1, 1., .2], [.25, .75, 0.]),
                            ([.1, .2, 1.], [.25, .375, .375])]:
            close(rules.optimum(np.tile(v, (16, 1)), 'Three')[0], expected)

    def test_exchange(self):
        rng = np.random.default_rng(52)
        ask = np.r_[rng.permutation(16), rng.permutation(16)]
        present = (ask < 8) == (np.arange(32) < 16)
        ix, pairs, donor = rules.pair_rows(ask, present, ask % 2)
        eq(ask[donor[ix[0]]], ask[donor[ix[1]]])
        self.assertEqual(pairs.shape, (4, 2, 2))
        prior = .75*rng.dirichlet(np.ones(3), len(ask))+[.25, 0., 0.]
        winner = prior[:, 1:].argmax(1)
        constants = rules.fixed(prior, winner, rng.random((32, 3, 32)))
        for budget in rules.BUDGETS:
            w = rules.assign(prior, prior, winner, donor, constants, budget)
            for v in w.values():
                close(v.sum(1), 1.)
            for key in ('Reassign', 'Mass'):
                eq(w[key][:, 0], prior[donor, 0])
                eq(w[key][:, 1:].argmax(1), winner)
            if budget == 'Two':
                eq(w['Reassign'], w['Mass'])
            else:
                close(w['Mass'][:, 1]/w['Mass'][:, 2], prior[:, 1]/prior[:, 2])

    def test_causal(self):
        rng = np.random.default_rng(52)
        p = rng.dirichlet(np.ones(3), 16)
        costs = rng.uniform(0., 8., (16, 3, 32))
        before = rules.utility.issued(p, costs)
        close(before.sum(1), -np.log2((np.exp2(-costs.sum(2))*p).sum(1)))
        costs[:, :, 7:] *= 2
        eq(before[:, :7], rules.utility.issued(p, costs)[:, :7])

    def test_fit(self):
        x = torch.randn(128, 2, 6, 7, dtype=torch.double)
        z = rules.Linear().double()
        self.assertEqual(sum(v.numel() for v in z.parameters()), 43)
        torch.testing.assert_close(z(x.flip(1)), z(x)[:, [0, 2, 1]])

    def test_limits(self):
        g = [[.001, .0001, .002]]*2
        cost = [.003, 0., .004]
        self.assertEqual(stats.verdict(g, cost), 'success')
        self.assertEqual(stats.verdict([[0., 0., 0.], g[1]], cost), 'negative')
        self.assertEqual(stats.verdict(g, [.005]*3), 'negative')
        self.assertEqual(stats.verdict(g, [.003, 0., .005]), 'inconclusive')
        self.assertEqual(stats.verdict([g[0], [.001, 0., .002]], cost), 'inconclusive')


def checks():
    for test in unittest.defaultTestLoader.loadTestsFromTestCase(Controls):
        test.debug()


if __name__ == '__main__':
    unittest.main()
