"""Independent checks for the matched slow-distractor stress test."""

import itertools
import random
import unittest

from check_hidden_neighbors import rows
from test_hidden_neighbors import explicit_r
import slow_decoys as s


class TestDecoys(unittest.TestCase):
    def test_histogram_and_single_arc(self):
        rng = random.Random(31)
        states = "0001111100"
        for vector in itertools.product((0, 1), repeat=len(states)):
            word = sum(bit << j for j, bit in enumerate(vector))
            new = s.slow(word, states, rng)
            s.guard([word], [new], states, [0])
            for lo, hi in ((0, 3), (3, 8), (8, 10)):
                block = [(new >> j) & 1 for j in range(lo, hi)]
                self.assertEqual(sum(block), sum(vector[lo:hi]))
                changes = sum(a != b for a, b in zip(block, block[1:] + block[:1]))
                self.assertLessEqual(changes, 2)
        self.assertRaises(RuntimeError, s.guard, [1], [2], "00", [])
        self.assertRaises(RuntimeError, s.guard, [1], [2], "01", [0])

    def test_centering(self):
        rng = random.Random(32)
        for _ in range(20):
            x, y = rng.getrandbits(s.N), rng.getrandbits(s.N)
            xs, ys = zip(*rows([x, y], s.N))
            dx = [int(a != b) for a, b in zip(xs, xs[1:])]
            dy = [int(a != b) for a, b in zip(ys, ys[1:])]
            self.assertAlmostEqual(s.strengths([x], y, "centered")[0], explicit_r(dx, dy))
            self.assertAlmostEqual(s.strengths([x], y, "level")[0], abs(explicit_r(xs, ys)))
            matches = sum(a == b for a, b in zip(dx, dy))
            self.assertEqual(s.strengths([x], y, "raw")[0], matches / (s.N - 1))

    def test_joint_silence(self):
        y = 1
        self.assertAlmostEqual(s.strengths([0], y, "raw")[0], (s.N - 2) / (s.N - 1))
        self.assertEqual(s.strengths([0], y, "centered")[0], 0.)
        self.assertEqual(s.strengths([y], y, "centered")[0], 1.)
        # An alternating mask complements every flip flag.
        alternate = int("01" * (s.N // 2), 2)
        self.assertEqual(s.strengths([y ^ alternate], y, "centered")[0], -1.)

    def test_layout_and_holdout(self):
        for seed in s.SEEDS:
            records, parents, decoys = s.collection(seed)
            self.assertEqual(len(parents), 32)
            self.assertEqual(len(set(decoys)), 32)
            self.assertEqual({i for pair in parents for i in pair}, set(range(64)) - set(decoys))
            for rule, d in records.items():
                x, y = d["test"]["visible"]
                self.assertEqual(x, d["test"]["hidden"][0])
                self.assertNotEqual(y, d["test"]["hidden"][1])
                held = set(rows(x, s.TEST))
                for observed in d["inputs"].values():
                    self.assertTrue(held.isdisjoint(rows(observed, s.N)))
                    for (a, b), target in zip(parents, d["results"]["visible"], strict=True):
                        expected = observed[a] & observed[b] if rule == "and" else observed[a] ^ observed[b]
                        self.assertEqual(expected, target)
                for (a, b), target in zip(parents, y, strict=True):
                    self.assertEqual(x[a] & x[b] if rule == "and" else x[a] ^ x[b], target)

    def test_only_histories_select(self):
        # Ties must ignore both the physical address and the distractor mask.
        for method in s.METHODS:
            model, = s.fit([0] * 64, [0], method)
            self.assertEqual(model["offered"], list(range(8)))
            self.assertEqual(model["pair"], [0, 1])


if __name__ == "__main__":
    unittest.main()
