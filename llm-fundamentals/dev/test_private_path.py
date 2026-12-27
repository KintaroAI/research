import unittest
import torch
from private_path import te, fork, check_parent, restore, additional


class TestPrivate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.net = te.Model(2000, 1).eval().requires_grad_(False)
        cls.tokens = torch.arange(64).view(2,32)

    def test_equal_start_and_size(self):
        logits = self.net(self.tokens)[0]
        for rank in (0, 2, 8, 32):
            model = fork(self.net, rank)
            self.assertTrue(torch.equal(logits, model(self.tokens)[0]))
            count = sum(p.numel() for p in additional(model).values())
            self.assertEqual(count, 9120*rank if rank else 1022976)
            if rank:
                check_parent(model, self.net)

    def test_private_round_trip(self):
        initial = te.model_hash(self.net)
        for rank in (0, 2):
            model = fork(self.net, rank)
            opt = torch.optim.AdamW(additional(model).values())
            for i in range(2):
                te.train_step(model, opt, self.tokens, 64)
            self.assertEqual(initial, te.model_hash(self.net))
            if rank:
                check_parent(model, self.net)
            values = additional(model)
            self.assertTrue(all(v.grad is not None and v.grad.abs().sum() > 0 for v in values.values()))
            replica = restore(self.net, rank, values)
            self.assertEqual(te.model_hash(model), te.model_hash(replica))
            self.assertFalse(torch.equal(model(self.tokens)[0], self.net(self.tokens)[0]))
