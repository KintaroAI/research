"""CPU fixtures for the C115 candidate list and marginal objective."""
import unittest

import numpy as np
import torch

import all_endpoints as a
import cue_endpoints as c
import patch_logic as p


class AllEndpoints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(177)
        self.board, tiles, y = c.render(c.data(560, 570, 3, 0, True), train=True)
        self.cues = torch.tensor(c.requests(tiles, 11401, train=True))
        self.target = torch.tensor(y)
        self.scores = torch.randn(3, 8, 12)
        self.pred = torch.randn(3, 16, 6)

    def test_held_streams(self):
        self.assertEqual(a.held_seeds(11401, False), (31401, 51401))
        self.assertEqual(a.held_seeds(11402, False), (31402, 51402))
        self.assertEqual(a.held_seeds(11401, True), (71401, 81401))
        self.assertEqual(a.held_seeds(11402, True), (71402, 81402))

    def test_same_six_forward_calls(self):
        known = p.oracle().requires_grad_(False)
        logits = a.candidates(known, torch.tensor(self.board))
        self.assertEqual(logits.shape, (3, 16, 6))
        np.testing.assert_array_equal(logits[..., :4].numpy() >= 0, self.target[..., ::2].numpy())
        self.assertFalse(logits.requires_grad)
        for i, (k, j) in enumerate(p.PAIRS):
            np.testing.assert_array_equal(logits[..., i].numpy() >= 0,
                                          np.tile(p.TRUTH[:, k] ^ p.TRUTH[:, j], (3, 1)))

    def test_mask_preserves_c114_loss_and_update(self):
        # Even with all six candidate values, the restricted update must be bit-identical.
        old, new = (c.CueReader(478) for _ in range(2))
        optimizers = [torch.optim.Adam(m.parameters(), lr=.005) for m in (old, new)]
        for _ in range(3):
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            baseline = c.marginal_loss(c.pair_scores(old(self.cues), True), self.pred[..., :4].contiguous(),
                                       self.target)
            masked = a.nll(a.routes(new(self.cues)), self.pred, self.target, "Mask").mean()
            self.assertTrue(torch.equal(baseline, masked))
            baseline.backward()
            masked.backward()
            for opt in optimizers:
                opt.step()
            for lhs, rhs in zip(old.parameters(), new.parameters()):
                self.assertTrue(torch.equal(lhs, rhs))

    def test_all_matches_direct_mixture(self):
        probs = self.pred.double().sigmoid().repeat_interleave(2, dim=-1)
        weights = self.scores.double().softmax(-1)
        mixture = torch.bmm(probs, weights.transpose(1, 2))
        expected = -torch.where(self.target.bool(), mixture, 1-mixture).log()
        actual = a.nll(self.scores.double(), self.pred.double(), self.target, "All")
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
        self.assertEqual(a.routes(torch.randn(3, 8, 2, 4)).shape, self.scores.shape)

    def test_cannot_supervise_diagonal_requests(self):
        for mode in a.MODES:
            with self.assertRaises(ValueError):
                a.nll(torch.randn(3, 12, 12), self.pred, torch.ones(3, 16, 12), mode)
            with self.assertRaises(ValueError):
                a.nll(self.scores, self.pred[..., :4], self.target, mode)

    def test_candidate_value_changes_only_all(self):
        altered = self.pred.clone()
        altered[..., 4:].neg_()
        for mode in a.MODES:
            injected = a.nll(self.scores, altered, self.target, mode)
            original = a.nll(self.scores, self.pred, self.target, mode)
            self.assertEqual(torch.equal(injected, original), mode == "Mask")

    def test_uniform_loss_derivative_and_intervention(self):
        known = p.oracle().requires_grad_(False)
        logits = a.candidates(known, torch.tensor(self.board))*100
        for mode in a.MODES:
            base, moved, gradient, error = a.measure(logits, self.target, mode)
            self.assertLess(error, 1e-5)
            self.assertEqual(bool((gradient[..., 8:] == 0).all()), mode == "Mask")
            if mode == "Mask":
                np.testing.assert_array_equal(moved, base)
            else:
                self.assertGreater((moved-base).mean((0, 1)).min(), 1.)

    def test_pair_scores_match_route_orders(self):
        vals = torch.randn(3, 8, 2, 4)
        actual = a.routes(vals)
        self.assertTrue(torch.equal(actual, c.pair_scores(vals)))
        for k, (i, j) in enumerate(c.ORDERS):
            self.assertTrue(torch.equal(actual[..., k], vals[..., 0, i] + vals[..., 1, j]))


if __name__ == "__main__":
    unittest.main()
