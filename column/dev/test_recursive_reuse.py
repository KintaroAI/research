"""C116 small fixtures. No archived weights, pilot fields or main-study data."""
import unittest

import numpy as np
import torch

import cue_endpoints as c
import recursive_reuse as r
import patch_logic as p


class TestComposition(unittest.TestCase):
    def test_schedule(self):
        for seed in (101, 102):
            calls = r.schedule(seed)
            expected = set((a, b) for a in range(6) for b in range(6) if a//2 != b//2)
            self.assertEqual(calls.shape, (240, 2))
            for cycle in calls.reshape(10, 24, 2):
                self.assertEqual(set(map(tuple, cycle)), expected)
            np.testing.assert_array_equal(np.bincount(calls.ravel()), [80]*6)
        self.assertFalse(np.array_equal(r.schedule(101), r.schedule(102)))

    def test_independent_cues(self):
        source = r.make_source(41, 24, 1)
        self.assertEqual(r.min_multiplicity(source), (2, 192))
        for key in source[0]:
            self.assertFalse(np.array_equal(source[0][key], source[1][key]))
        for fields in source:
            for key in ("positions", "cue_positions"):
                self.assertTrue((fields[key].sum(-1)%2 == 1).all())

    def test_noncommutative_composition(self):
        bits = p.TRUTH[:, np.array(p.PAIRS)].sum(-1)%2
        labels = np.tile(bits, (2, 2, 1, 1))
        values = torch.tensor((2*labels-1)*np.random.default_rng(9).uniform(.6, 1, labels.shape))
        model = r.known_upper()
        target = r.targets(labels)
        self.assertEqual(target.shape, (2, 256, 6, 6))
        for sent, expected in ((False, target), (True, 2-target)):
            score = r.upper_logits(model, values, sent).argmax(-1)
            np.testing.assert_array_equal(score, expected)
        for i in range(6):
            for j in range(6):
                np.testing.assert_array_equal(np.bincount(target[0, :, i, j]), [64, 128, 64])
        routes = np.tile(2*np.arange(6), (2, 2, 1))
        addresses = np.tile(np.argsort(c.KEY[11401]), (2, 2, 1))
        pred = dict(answers=target, swapped=2-target, routes=routes, addresses=addresses)
        summary = r.summarize(pred, labels, 11601)
        self.assertTrue(summary["passes"])
        self.assertEqual(summary["withheld"]["eligible"], 24)
        routes[:, 0] ^= 2
        pred.update(answers=r.gather(target, routes), swapped=r.gather(2-target, routes))
        summary = r.summarize(pred, labels, 11601)
        self.assertFalse(summary["passes"])
        self.assertEqual(summary["practiced"]["eligible"], 0)
        self.assertEqual(summary["practiced"]["right"], 48*128)

    def test_marginal_matches_ordered_enumeration(self):
        torch.manual_seed(11)
        scores = torch.randn(3, 2, 12, dtype=torch.double, requires_grad=True)
        logits = torch.randn(3, 5, 6, 6, 3, dtype=torch.double, requires_grad=True)
        result = r.mixture(scores, logits).exp()
        weights = scores.softmax(-1)
        p_given = logits.softmax(-1)
        direct = sum((weights[:, 0, a]*weights[:, 1, b])[:, None, None]*p_given[:, :, a//2, b//2]
                     for a in range(12) for b in range(12))
        torch.testing.assert_close(result, direct)
        torch.testing.assert_close(result.sum(-1), torch.ones((3, 5), dtype=torch.double))
        first = torch.autograd.grad(result[..., 0].sum(), (scores, logits))
        second = torch.autograd.grad(direct[..., 0].sum(), (scores, logits))
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)
            self.assertTrue(a.abs().sum() > 0)

    def test_permutation_moves_only_board_a(self):
        router = c.CueReader(11400).double()
        tiles = torch.randn(4, 2, 2, 16, 16, dtype=torch.double)
        true = r.route_logits(router, tiles, False)
        broken = r.route_logits(router, tiles, True)
        torch.testing.assert_close(true[:, 1], broken[:, 1])
        torch.testing.assert_close(true[:, 0], broken[:, 0, r.PERMUTE])
        for j, k in enumerate(r.PERMUTE):
            self.assertFalse(set(c.ORDERS[j]) & set(c.ORDERS[k]))

    def test_store_and_restore(self):
        original = r.fresh(77)
        other = r.fresh(78)
        snapshot = {"a."+k: v for k, v in p.weights(original).items()}
        r.restore(other, snapshot, "a")
        for k, v in p.weights(other).items():
            np.testing.assert_array_equal(v, snapshot["a."+k])


if __name__ == "__main__":
    unittest.main()
