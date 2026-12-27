import unittest

import numpy as np
import torch

import lock_map as lm


class TestLock(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.parent = lm.te.Model(200, 0).requires_grad_(False)
        self.ids = torch.tensor(list(b' iris or spring '))[None]

    def test_decision(self):
        def decision(keys, gain):
            states = {str(i): dict(mapping=torch.eye(27)[lm.oracle(key)])
                      for i, key in zip(lm.READS, keys, strict=True)}
            a = np.ones(160*128)
            a[:96*128] *= 4
            a[96*128:] += gain
            return lm.choose_lock(states, a, np.ones_like(a))['accepted']
        self.assertTrue(decision(['H']*3, .029))
        self.assertFalse(decision(['H']*3, .031))
        self.assertTrue(decision(['io']*3, .08))
        self.assertFalse(decision(['rs', 'io', 'io'], .08))
        invalid = torch.eye(27)
        invalid[2] = invalid[3]
        records = {str(i): dict(mapping=invalid) for i in lm.READS}
        costs = np.ones(160*128)
        self.assertFalse(lm.choose_lock(records, costs, costs)['accepted'])

    def test_tied_permutation(self):
        for key in lm.CASES:
            perm = lm.oracle(key)
            index = torch.tensor(list(lm.spell(bytes(range(256)), key)))
            model = lm.translated(self.parent, perm, False)
            self.assertFalse(model.private())
            self.assertTrue(torch.equal(model(index[self.ids]), self.parent(self.ids)[0][:, :, index]))

    def test_vectors_only(self):
        before = lm.te.model_hash(self.parent)
        perm = lm.oracle('rs')
        branch = lm.translated(self.parent, perm, True)
        trial = lm.Trial(branch, .003, torch.tensor(perm, dtype=torch.uint8))
        original = {k: v.detach().clone() for k, v in branch.named_parameters()}
        self.assertEqual(sum(p.numel() for p in trial.params.values()), 3072)
        trial.snapshot(160)
        self.assertTrue(torch.equal(lm.restore(self.parent, trial.states['160'])(self.ids), branch(self.ids)))
        trial.advance(self.ids, 160)
        self.assertEqual(trial.opt_bytes(), 24648)
        for k, p in branch.named_parameters():
            self.assertEqual(p.grad is not None, p.ndim == 1)
            if p.ndim > 1:
                self.assertTrue(torch.equal(original[k], p))
        self.assertTrue(any(not torch.equal(original[k], p) for k, p in trial.params.items()))
        self.assertEqual(lm.te.model_hash(self.parent), before)

    def test_first_visits_are_alternatives(self):
        costs = tuple(np.tile(x, 3*128) for x in (1., 5., 9.))
        prior = (.01, .1, .89)
        scores = lm.first_returns(costs, prior)
        self.assertEqual(len(set(scores)), 1)
        chained = lm.bs.route(*costs, prior)[0]
        self.assertAlmostEqual(scores[0], chained[:128].mean())
        self.assertGreater(scores[1], chained[128:256].mean())

    def test_capacity(self):
        def arm(size, online, held):
            point = dict(online=online, probes={'H': dict(assigned=held)}, worst=.01)
            return dict(private_bytes=size, points={'512': point}, first_return=[1., 1.])
        arms = dict(fixed=arm(0, 2., 2.), exact=arm(27, .8, .8), map=arm(2916, 1., 1.02),
                    lock=arm(27, 1., 1.), adapt=arm(12315, 1., 1.), full=arm(2248704, 1., 1.))
        self.assertEqual(lm.decide(arms, True)['smallest'], 'lock')
        self.assertEqual(lm.decide(arms, False)['smallest'], 'map')
        arms['lock'] = arm(27, 1.04, .8)
        arms['map'] = arm(2916, .8, 1.04)
        self.assertEqual(lm.decide(arms, True)['smallest'], 'adapt')
        arms['full'] = arm(2248704, 1., 1.99)
        self.assertIsNone(lm.decide(arms, True)['smallest'])


if __name__ == '__main__':
    unittest.main()
