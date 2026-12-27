"""F00042. Compare packed updates with separate CPU networks and torch optimizers."""

import unittest

import torch
from torch import nn
from torch.nn import functional as F

from independent_mlp import Bank, PARAMS


def reference(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(nn.Linear(216, 16), nn.GELU(), nn.Linear(16, 27))
    opt = torch.optim.Adam(model.parameters(), lr=.003, betas=(.9, .99), eps=1e-8,
                           weight_decay=0, foreach=False)
    return model, opt


def state(bank):
    return bank.weights, bank.m, bank.v, bank.steps


class IndependentModels(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)

    def test_same_start_and_independent_storage(self):
        rng = torch.get_rng_state()
        tiny = Bank(1, device='cpu')
        many = Bank(200, device='cpu')
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(PARAMS, 3931)
        self.assertEqual(many.weights.shape, (200, 3931))
        self.assertTrue(torch.equal(many.weights, tiny.weights.expand(200, -1)))
        self.assertTrue(all(t.count_nonzero() == 0 for t in state(many)[1:]))
        self.assertFalse(torch.equal(tiny.weights, Bank(1, seed=1, device='cpu').weights))
        many.weights[17].zero_()
        self.assertTrue(torch.equal(many.weights[18], tiny.weights[0]))

    def test_repeated_ids_with_independent_adam(self):
        bank = Bank(6, device='cpu')
        models = [reference(2742) for _ in range(6)]
        rng = torch.Generator().manual_seed(20261227)
        # Different update counts. Leave 0 idle after its first step and then
        # bring it back in the same batch as a new model. Never train 4.
        for labels in ([3, 0, 3, 3, 2, 0], [3, 3, 2], [3], [5, 0, 5, 3, 3, 1, 5]):
            ids = torch.tensor(labels)
            x = torch.randint(27, (len(labels), 8), generator=rng)
            y = torch.randint(27, (len(labels),), generator=rng)
            x[0] = 26
            inputs = F.one_hot(x, 27).flatten(1).float()
            saved = [t.clone() for t in state(bank)]
            old_logits = bank.logits(x, ids)
            self.assertFalse(old_logits.requires_grad)
            self.assertTrue(all(torch.equal(t, s) for t, s in zip(state(bank), saved)))
            values = bank.step(x, y, ids)
            self.assertFalse(values.requires_grad)
            self.assertEqual(values.shape, y.shape)
            torch.testing.assert_close(values, F.cross_entropy(old_logits, y, reduction='none'))
            for i, (model, opt) in enumerate(models):
                take = ids == i
                if not take.any():
                    for current, before in zip(state(bank), saved):
                        self.assertTrue(torch.equal(current[i], before[i]))
                    continue
                opt.zero_grad(set_to_none=True)
                scores = model(inputs[take])
                costs = F.cross_entropy(scores, y[take], reduction='none')
                torch.testing.assert_close(old_logits[take], scores, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(values[take], costs, atol=2e-6, rtol=2e-6)
                costs.mean().backward()
                opt.step()
                for tensor, field in [(bank.weights, None), (bank.m, 'exp_avg'),
                                      (bank.v, 'exp_avg_sq')]:
                    ref = [p.detach() if field is None else opt.state[p][field]
                           for p in model.parameters()]
                    flat = torch.cat([v.flatten() for v in ref])
                    torch.testing.assert_close(tensor[i], flat, rtol=2e-5, atol=2e-7)
                self.assertTrue(all(int(opt.state[p]['step']) == int(bank.steps[i])
                                    for p in model.parameters()))
        self.assertEqual(bank.steps.tolist(), [2, 1, 2, 4, 0, 1])

    def test_duplicate_samples_have_unit_total_weight(self):
        bank = Bank(3, seed=17, device='cpu')
        ids = torch.tensor([0] + [2] * 127)
        x = torch.arange(8).expand(128, 8)
        y = torch.zeros(128, dtype=torch.long)
        with torch.no_grad():
            bank.step(x, y, ids)
        self.assertEqual(bank.steps.tolist(), [1, 0, 1])
        for t in state(bank)[:3]:
            torch.testing.assert_close(t[0], t[2], rtol=3e-5, atol=2e-7)

    def test_branch_invariance_to_neighbors(self):
        left, right = (Bank(4, device='cpu') for _ in range(2))
        x = torch.arange(48).reshape(6, 8) % 27
        y = torch.arange(6)
        ids = torch.tensor([1, 0, 1, 2, 3, 2])
        for _ in range(3):
            left.step(x, y, ids)
            right.step(x[ids == 1], y[ids == 1], ids[ids == 1])
        for a, b in zip(state(left), state(right)):
            torch.testing.assert_close(a[1], b[1], rtol=2e-5, atol=2e-7)


if __name__ == '__main__':
    unittest.main()
