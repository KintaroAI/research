"""Check gate isolation, scalar feedback and matched trial permutations."""

from collections import Counter
from itertools import combinations, permutations
import unittest

import wall_credit as wc
import wall_symbols as ws


class CreditTests(unittest.TestCase):
    def test_subset_competition(self):
        for seed in (0, 1):
            for k, width in ((2, 1), (4, 2)):
                actual = wc.gates(k, seed)
                self.assertEqual(sorted(g.axes for g in actual), list(combinations(range(3), width)))
                for gate in actual:
                    for sample in ((0, 0, 0), (1, 1, 1)):
                        gate.send(sample, learn=True)
                    for i in range(3):
                        perturbed = tuple(int(j == i) for j in range(3))
                        if i not in gate.axes:
                            self.assertEqual(gate.send(perturbed), gate.send((0, 0, 0)))
                    self.assertEqual(len(gate.sums[0]), width)

    def test_every_permutation_and_tie(self):
        samples = [[1]*n + [0]*(64-n) for n in (14, 20, 19)]
        winners = [wc.select([samples[i] for i in order]) for order in permutations(range(3))]
        self.assertEqual(Counter(winners), {0: 2, 1: 2, 2: 2})
        self.assertEqual(wc.select([samples[0], samples[1], samples[1]]), 1)
        self.assertEqual(wc.select([samples[0]]*3), 0)

    def test_reject_extra_information(self):
        for invalid in (2, -1, (0, 1), 1.0, True):
            with self.assertRaises(ValueError):
                wc.select([[0]*64, [0]*64, [0]*63+[invalid]])
        for size in (0, 63, 65):
            with self.assertRaises(ValueError):
                wc.select([[0]*64, [0]*64, [0]*size])

    def test_no_separate_command_at_sender(self):
        class Stub:
            def __init__(self):
                self.inputs = []
            def send(self, local, learn):
                self.inputs.append(local)
                return 1
        sender = Stub()
        wc.sweep(sender, ws.Receiver(2), [((0, 1, 1, 0), (0, 1), side) for side in (0, 1)])
        self.assertEqual(sender.inputs, [(0, 1, 1)]*2)

    def test_prior_schedules_and_counts(self):
        for seed in (0, 1):
            original = list(wc.schedule(seed))
            self.assertEqual(original, list(wc.schedule(seed)))
            self.assertEqual(len(original), 16)
            for block in original:
                self.assertEqual(len(set(block)), 64)
                self.assertEqual(sum(side for _, _, side in block), 32)
                self.assertTrue(all(sum(layout) % 2 == 0 for layout, _, _ in block))


if __name__ == '__main__':
    unittest.main()
