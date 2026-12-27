import unittest

import numpy as np
import torch

import branch_size as bs
from third_branch import three


class TestSize(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = bs.te.Model(200, 0).requires_grad_(False)
        self.ids = torch.tensor(list(b' ii o cat'))[None]

    def test_transform(self):
        text = b' a quick brown fox '
        for key in bs.CONDITIONS:
            self.assertEqual(bs.transform(bs.transform(text, key), key), text)
        self.assertEqual(bs.transform(text, 'reverse'), b' a kciuq nworb xof ')
        self.assertEqual(bs.transform(text, 'io'), b' a quock briwn fix ')

    def test_only_private_updates(self):
        original = bs.te.model_hash(self.net)
        for mode, count in dict(map=729, vectors=3072, last=197760, full=562176).items():
            model = bs.Branch(self.net, mode)
            private = model.private()
            self.assertEqual(sum(p.numel() for p in private.values()), count)
            self.assertTrue(torch.equal(self.net(self.ids)[0], model(self.ids)))
            before = {n: p.detach().clone() for n, p in model.named_parameters()}
            opt = torch.optim.AdamW(private.values(), lr=.001)
            bs.losses(model, self.ids).mean().backward()
            opt.step()
            for k, p in model.named_parameters():
                self.assertEqual(k in private, p.grad is not None)
                if k not in private:
                    self.assertTrue(torch.equal(before[k], p))
            self.assertTrue(any(not torch.equal(before[k], p) for k, p in private.items()))
            self.assertEqual(original, bs.te.model_hash(self.net))

    def test_map_both_directions(self):
        model = bs.Branch(self.net, 'map')
        table = torch.arange(256)
        table[105], table[111] = 111, 105
        with torch.no_grad():
            model.mapping.copy_(model.mapping[[bs.SYMBOLS.index(i) for i in bs.transform(bs.SYMBOLS, 'io')]])
        self.assertTrue(torch.equal(model(table[self.ids]), self.net(self.ids)[0][:, :, table]))

    def test_router(self):
        cost = np.random.default_rng(96).random((207, 3))*8
        a, prior = bs.route(*cost[:79].T)
        b, final = bs.route(*cost[79:].T, prior)
        ref, w = three(np.vstack([cost, np.zeros(3)]), bs.PRIOR)
        np.testing.assert_allclose(np.r_[a, b], ref[:-1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(prior, w[79], rtol=0, atol=1e-12)
        np.testing.assert_allclose(final, w[-1], rtol=0, atol=1e-12)

    def test_decision(self):
        def arm(n, online, held, worst=0.):
            point = dict(online=online, probes={'H': dict(assigned=held)}, worst=worst)
            return dict(params=n, points={'512': point})
        arms = dict(fixed=arm(0, 2, 2), map=arm(729, 1.01, 1.01), full=arm(562176, 1, 1))
        decision = bs.decide(arms)
        self.assertEqual(decision['smallest'], 'map')
        self.assertTrue(bs.confirm({'io': dict(decision=decision)}))
        self.assertFalse(bs.confirm({'H': dict(decision=decision)}))
        for failure in [arm(729, 1.04, 1), arm(729, 1, 1.04), arm(729, 1, 1, .04)]:
            arms['map'] = failure
            self.assertEqual(bs.decide(arms)['smallest'], 'full')
        arms['full'] = arm(562176, 1, 1.99)
        self.assertFalse(bs.decide(arms)['valid'])


if __name__ == '__main__':
    unittest.main()
