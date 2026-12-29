"""Artificial C119 checks. No saved task models or evaluated scene streams."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import check_selector_swap as q
from check_recursive_reuse import close
import selector_swap as s


class SwapTests(unittest.TestCase):
    def test_marginal_derivatives(self):
        torch.manual_seed(127)
        raw = torch.randn(2, 2, 4, dtype=torch.double)
        logits = torch.randn(1, 256, 6, 6, 3, dtype=torch.double)
        target = torch.randint(3, (256,))
        direct = s.ordered_gradient(raw, logits, target)
        other = q.gradient(raw.numpy(), logits[0].numpy().transpose(1, 2, 0, 3), target.numpy())
        close(direct, other)
        raw.requires_grad_()
        loss = torch.nn.functional.nll_loss(s.r.mixture(s.c.pair_scores(raw), logits)[0], target)
        grad = torch.autograd.grad(loss, raw)[0].numpy()
        close(direct, grad)
        close(grad.sum(-1), np.zeros((2, 2)))

    def test_new_requests(self):
        old = np.array(s.p.PAIRS)
        moved = s.CHANGE[old]
        ids = s.PAIR_ID[moved[:, 0], moved[:, 1]]
        q.equal(ids, [0, 1, 5, 4, 3, 2])
        for key in (11601, 11602, 11701, 11702):
            original = s.symbol_key(key, False)
            q.equal(original[[1, 0, 2, 3]], s.symbol_key(key))
            q.equal(np.array(q.shifted(s.t.origin(key)))[original], s.symbol_key(key))

    def test_new_rounds(self):
        for seed in (999, 860):
            extra = s.extension(seed)
            q.equal(extra, q.schedule(seed+300, 12))
            for block in extra.reshape(12, 24, 2):
                self.assertEqual(len(np.unique(block, axis=0)), 24)
                self.assertFalse((block[:, 0]//2 == block[:, 1]//2).any())

    def test_feedback_without_symbol_targets(self):
        # Code symbol k as a one-hot array. The selector returns the raw code.
        class Code(torch.nn.Module):
            def forward(self, x):
                return x
        rng = np.random.default_rng(1020)
        bits = s.p.TRUTH
        labels = np.stack([bits[:, i] ^ bits[:, j] for i, j in s.p.PAIRS], -1)
        actual = np.tile(labels, (24, 2, 1, 1))
        values = (2*actual-1)*rng.uniform(.7, 1, actual.shape)
        cues = torch.eye(4, dtype=torch.double)[s.CHANGE[np.array(s.p.PAIRS)]]
        bank = dict(labels=actual, values=torch.tensor(values), cues=cues.repeat(24, 2, 1, 1, 1))
        with tempfile.TemporaryDirectory() as folder:
            before, stats = s.rekey(s.r.known_upper(), Code(), bank, s.r.schedule(901)[:24], Path(folder))
            self.assertEqual(stats["permutation"], [1, 0, 2, 3])
            self.assertEqual(stats["key_errors"], 0)
            self.assertGreater(stats["runner_up"], 0)
            self.assertEqual(before[0], 0)
            self.assertTrue((before[:stats["locked"]] == 0).all())
            self.assertTrue((before[stats["locked"]:] != 0).all())

    def test_acquisition_and_preservation_are_independent(self):
        goals = np.argsort(s.symbol_key(11601))
        addresses = np.tile(goals, (481, 24, 2, 1))
        choices = np.tile(np.arange(0, 12, 2), (481, 24, 2, 1))
        final = {192: dict(passes=True), 480: dict(passes=True)}
        addresses[1, 0, 0, s.symbol_key(11601)[2]] = 1
        record = s.summarize(11601, final, addresses, choices)
        self.assertTrue(record["192"]["acquired"])
        self.assertFalse(record["192"]["protected"])
        self.assertEqual(record["first_changed_round"], 24)
        self.assertEqual(record["first_full_round"], 25)
        addresses[1, 0, 0] = goals
        addresses[191, 0, 0, s.symbol_key(11601)[0]] = 2
        record = s.summarize(11601, final, addresses, choices)
        self.assertFalse(record["192"]["acquired"])
        self.assertTrue(record["192"]["protected"])
        self.assertTrue(record["480"]["acquired"])


if __name__ == "__main__":
    unittest.main()
