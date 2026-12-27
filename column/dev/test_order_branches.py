"""Independent controls for temporal routing, frozen testing and chain restoration."""

from collections import Counter
from itertools import product
import unittest

import order_branches as ob


class OrderTests(unittest.TestCase):
    def test_timing_and_trace(self):
        self.assertEqual(Counter(n for n, i, j in ob.CASES), {8:15, 16:91})
        for case in ob.CASES:
            n, i, j = case
            ab, ba = (ob.cues(case, r) for r in ob.RULES)
            self.assertEqual(ab[0], ba[0])
            self.assertEqual(ab[-1], ba[-1])
            self.assertEqual(ob.context(ab, 'counts'), ob.context(ba, 'counts'))
            self.assertEqual(ob.context(ab, 'adjacent') == ob.context(ba, 'adjacent'), j > i + 1)
            for stream in (ab, ba):
                pairs = Counter((stream[p], stream[q]) for p in range(n) for q in range(p + 1, n))
                self.assertEqual(ob.context(stream, 'trace'), pairs)

    def test_credit_follows_observation_after_the_prediction(self):
        learner = ob.Learner('trace')
        cues = [ob.cues((8, 2, 3), r) for r in ob.RULES]
        rows = [ob.target(ob.LESSON, r) for r in ob.RULES]
        self.assertIsNone(learner.select(cues[0]))
        # Deliberately invert the simulator's cue association for this unit test.
        learner.update(cues[1], ob.LESSON, rows[0])
        original = learner.branches[0].state()
        self.assertEqual(learner.select(cues[0]), 0)
        learner.update(cues[0], ob.LESSON, rows[1])
        self.assertEqual(learner.branches[0].state(), original)
        self.assertEqual([learner.select(c) for c in cues], [1, 0])
        self.assertEqual(learner.branches[learner.select(cues[0])].forecast(ob.LESSON), rows[1])
        self.assertEqual(learner.branches[learner.select(cues[1])].forecast(ob.LESSON), rows[0])

    def test_independent_target_and_inverse(self):
        for table_index, r in enumerate(ob.RULES):
            learner = ob.Learner('trace')
            learner.update(ob.cues((8, 3, 4), r), ob.LESSON, ob.target(ob.LESSON, r))
            branch = learner.branches[0]
            for bits in product((0, 1), repeat=8):
                row = tuple(ob.TILES[t] for t in bits)
                for actual_index, rule in enumerate(ob.RULES):
                    expected = tuple(ob.TILES[a ^ b ^ actual_index] for a, b in zip(bits, bits[1:]))
                    self.assertEqual(ob.target(row, rule), expected)
                    if actual_index == table_index:
                        self.assertEqual(branch.forecast(row), expected)
                    count, restored = branch.restore(row[0], expected)
                    self.assertEqual(count, 1)
                    # Under the opposite rule the error propagates to every odd position.
                    self.assertEqual(restored, tuple(ob.TILES[b ^ ((table_index ^ actual_index) * (i % 2))]
                                                     for i, b in enumerate(bits)))

    def test_inconsistent_support_stops(self):
        learner = ob.Learner('counts')
        for r in ob.RULES:
            learner.update(ob.cues((8, 1, 2), r), ob.LESSON, ob.target(ob.LESSON, r))
        with self.assertRaisesRegex(ValueError, 'No spare'):
            learner.update(ob.cues((8, 3, 4), 'XOR'), ob.LESSON, (ob.TILES[0],) * 4)

    def test_one_table_limit(self):
        learner = ob.Learner('shared')
        for r in ob.RULES:
            result = ob.target(ob.LESSON, r)
            learner.update(ob.cues((8, 1, 2), r), ob.LESSON, result)
            self.assertEqual(len(learner.branches), 1)
            self.assertEqual(learner.branches[0].forecast(ob.LESSON), result)


if __name__ == '__main__':
    unittest.main()
