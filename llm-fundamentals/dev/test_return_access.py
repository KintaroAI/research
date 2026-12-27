"""CPU checks of the matching, probability and unit conventions in task 00083."""
import hashlib
import math
from pathlib import Path
import unittest

import numpy as np
import torch

import dream_check
import return_access as access
import third_branch as branch
import winner_learns

ARCHIVE = Path.home() / "data/research/llm-fundamentals/exp_00094/losses.npz"
DIGEST = "3d62f8da3a942d7aebc912cbadff588c1543a181fae01926589f98ade804913d"


def reference(nats, prior):
    """Independent likelihood calculation in natural units with explicit transitions."""
    k = len(prior)
    h = 1 / 256
    switch = np.full((k, k), h / (k - 1))
    np.fill_diagonal(switch, 1 - h)
    p = np.asarray(prior, dtype=np.float64)
    costs, weights = [], []
    for likelihood in np.exp(-nats.astype(np.float64)):
        weights.append(p)
        joint = p * likelihood
        costs.append(-math.log2(joint.sum()))
        p = (joint / joint.sum()) @ switch
    return np.array(costs), np.stack(weights)


class ReturnAccessTest(unittest.TestCase):
    def test_one_return_can_qualify_only_with_enough_headroom(self):
        # P is 32 times as likely as either alternative on target one only.
        bits = np.full((128, 3), 6.)
        bits[0, 0] = 1.
        low, _ = access.first_return(bits, [.01, .49, .50], 0)
        high, _ = access.first_return(bits, [1 / 3] * 3, 0)
        self.assertLess(access.gap_bound(1 / 3), .03)
        for key, result in low.items():
            self.assertAlmostEqual(result["A"], 5 / 128)
            self.assertAlmostEqual(result["B"], math.log2(1.31) / 128)
            self.assertTrue(result["flag"])
            self.assertFalse(high[key]["flag"])
        with self.assertRaises(ValueError):
            access.first_return(bits[:-1], [.01, .49, .50], 0)

    def test_carried_priors_and_causality(self):
        costs = np.random.default_rng(83).uniform(.01, 6, size=(128, 3))
        prior = [.35, .03, .62]
        for parent in (0, 1):
            runs = access.compare(costs, prior, parent)
            changed = costs.copy()
            changed[4:, 1] *= 2
            later = access.compare(changed, prior, parent)
            for name, (loss, weights) in runs.items():
                np.testing.assert_array_equal(later[name][0][:4], loss[:4])
                np.testing.assert_array_equal(later[name][1][:5], weights[:5])
                nats = costs * math.log(2)
                p = np.array(prior)
                if name != "all":
                    drop, keep = (parent, 2) if name.endswith("parent") else (2, parent)
                    if name.startswith("replace"):
                        nats[:, drop] = nats[:, keep]
                    else:
                        p[keep] += p[drop]
                        p = np.delete(p, drop)
                        nats = np.delete(nats, drop, axis=1)
                expected, priors = reference(nats, p)
                np.testing.assert_allclose(loss, expected, rtol=0, atol=1e-12)
                np.testing.assert_allclose(weights, priors, rtol=0, atol=1e-12)

    @unittest.skipUnless(ARCHIVE.is_file(), "needs the F94 open loss archive")
    def test_identical_clone_on_archived_draw(self):
        self.assertEqual(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), DIGEST)
        with np.load(ARCHIVE) as data:
            raw = data["2915-64-SG"]
        self.assertEqual(raw.shape, (2, 64, 2, 128))
        for generator, expected in enumerate(dream_check.cost(raw)):
            nats = raw[generator].transpose(0, 2, 1).reshape(-1, 2)
            pair = winner_learns.scores(nats)["routed"]
            self.assertEqual(float(pair.mean()), expected)
            for parent in (0, 1):
                clone = nats[:, [0, 1, parent]]
                bits = branch.logits_cost(torch.from_numpy(clone))
                prior = branch.split_prior(.5, parent)
                runs = access.compare(bits, prior, parent)
                triple = runs["all"][0]
                oracle, _ = reference(clone, prior)
                np.testing.assert_allclose(triple, oracle, rtol=0, atol=1e-12)
                for name in ("parent", "copy"):
                    np.testing.assert_allclose(runs["without_" + name][0], pair, rtol=0, atol=1e-12)
                    np.testing.assert_array_equal(runs["replace_" + name][0], triple)
                delta = pair - triple
                self.assertAlmostEqual(delta[0], 0., places=12)
                self.assertGreater(abs(delta[1]), 1e-8)
                print(f"generator {generator}, parent {parent}, mean pair minus three {delta.mean():+.9f} bpc")
