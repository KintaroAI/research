"""C114 CPU fixtures with independent synthetic backgrounds."""
import unittest

import numpy as np
import torch

import cue_endpoints as c
import patch_logic as p


class CueTest(unittest.TestCase):
    def setUp(self):
        self.batch = c.data(935, 963, 3, 0, train=True)
        self.images, self.tiles, self.labels = c.render(self.batch)
        self.seed = c.SEEDS[0]

    def test_no_diagonal_requests_in_training(self):
        board, symbols, labels = c.render(self.batch, train=True)
        np.testing.assert_array_equal(self.images, board)
        np.testing.assert_array_equal(labels, self.labels[..., :8])
        self.assertEqual(labels.shape, (3, 16, 8))
        np.testing.assert_array_equal(labels.sum(1), np.full((3, 8), 8))
        pairs = c.requests(symbols, self.seed, train=True)
        estimates = c.oracle(self.seed)(torch.tensor(pairs))
        np.testing.assert_array_equal(estimates.argmax(-1).numpy()[0], c.ORDERS[:8])
        self.assertEqual(c.pair_scores(estimates, True).shape, (3, 8, 8))
        self.assertEqual(c.pair_scores(estimates).shape, (3, 8, 12))
        for pair in c.ORDERS[:8]:
            self.assertNotIn(sorted(pair), [sorted(x) for x in c.ORDERS[8:]])

    def test_marker_flip_does_not_change_request(self):
        altered = {k: v.copy() for k, v in self.batch.items()}
        altered["bg"] *= -1
        altered["positions"] = 4 - altered["positions"]
        other, tiles, labels = c.render(altered)
        self.assertFalse(np.array_equal(other, self.images))
        np.testing.assert_array_equal(tiles, self.tiles)
        np.testing.assert_array_equal(labels, self.labels)

    def test_exact_answers_and_interventions(self):
        frozen = p.oracle().requires_grad_(False)
        plane = c.encode(frozen, self.images, "cpu")
        fixed = c.fixed_answers(frozen, plane)
        for seed in c.SEEDS:
            known = c.oracle(seed)
            cues = torch.tensor(c.requests(self.tiles, seed))
            pred = c.evaluate(frozen, known, plane, cues)
            np.testing.assert_array_equal(pred["logits"] >= 0, self.labels)
            np.testing.assert_array_equal(pred["damaged"] >= 0, self.labels[..., c.EXCHANGE])
            symbols = c.tile_hits(known, self.tiles, seed, "cpu")
            totals = c.score(pred, self.labels, fixed, symbols)
            self.assertTrue(totals["passed"])
            self.assertEqual(totals["sides"]["blind"], 240)
            self.assertEqual(totals["diagonals"]["blind"], 144)
            self.assertEqual(totals["diagonals"]["fixed"], 96)
            pred["damaged"] = pred["logits"]
            self.assertFalse(c.score(pred, self.labels, fixed, symbols)["passed"])

    def test_order_errors_detected_even_if_xor_right(self):
        frozen = p.oracle().requires_grad_(False)
        plane = c.encode(frozen, self.images, "cpu")
        known = c.oracle(self.seed)
        cues = torch.tensor(c.requests(self.tiles, self.seed))
        pred = c.evaluate(frozen, known, plane, cues.flip(2))
        totals = c.score(pred, self.labels, c.fixed_answers(frozen, plane), np.ones((3, 4), bool))
        self.assertEqual(totals["whole"], 48)
        self.assertFalse(totals["passed"])
        self.assertEqual(totals["sides"]["ordered"], 0)
        self.assertEqual(totals["sides"]["unordered"], 24)

    def test_marginal_probability(self):
        rng = np.random.default_rng(57)
        q = rng.normal(size=(3, 8, 8))
        logits = rng.normal(size=(3, 16, 4))
        labels = self.labels[..., :8]
        weights = np.exp(q)/np.exp(q).sum(-1, keepdims=True)
        probability = (1/(1+np.exp(-logits))) @ weights.reshape(3, 8, 4, 2).sum(-1).transpose(0, 2, 1)
        expected = -np.log(np.where(labels, probability, 1-probability)).mean()
        actual = c.marginal_loss(torch.tensor(q), torch.tensor(logits), torch.tensor(labels))
        self.assertAlmostEqual(actual.item(), expected, places=10)
        with self.assertRaises(ValueError):
            c.marginal_loss(torch.tensor(q), torch.tensor(logits), torch.tensor(self.labels))

    def test_only_cue_model_receives_gradient(self):
        model = c.CueReader(938)
        self.assertEqual(sum(v.numel() for v in model.parameters()), 474)
        cues = torch.tensor(c.requests(self.tiles, self.seed, True))
        candidate = p.oracle().requires_grad_(False)
        logits = candidate(torch.tensor(self.images.reshape(-1, 40, 40))).reshape(3, 16, 4)
        loss = c.marginal_loss(c.pair_scores(model(cues), True), logits, torch.tensor(self.labels[..., :8]))
        loss.backward()
        self.assertTrue(all(v.grad is None for v in candidate.parameters()))
        self.assertTrue(all(v.grad is not None for v in model.parameters()))
        self.assertGreater(model.cue.blocks[0].q.bias.grad.abs().sum(), 0)
        self.assertGreater(model.cue.blocks[1].q.bias.grad.abs().sum(), 0)

    def test_joint_choice_requires_distinct_addresses(self):
        scores = torch.tensor([[[4., 1., 0., 0.], [4., 2., 3., 0.]]])
        choice = int(c.pair_scores(scores).argmax())
        np.testing.assert_array_equal(c.ORDERS[choice], [0, 2])


if __name__ == "__main__":
    unittest.main()
