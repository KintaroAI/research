"""Independent truth-table and exhaustive completion checks for the local cells."""

from itertools import product
import unittest

from neighbor_cells import LocalRule


PATCHES = ((1., 0., 0., 1.), (0., 1., 1., 0.))


def next_row(bits, rule):
    return [rule[2 * a + b] for a, b in zip(bits, bits[1:])]


def observed(rule, reverse=False):
    bits = [1, 1, 0, 0, 1] if reverse else [0, 0, 1, 1, 0]
    model = LocalRule()
    model.observe([PATCHES[i] for i in bits],
                  [PATCHES[i] for i in next_row(bits, rule)])
    return model, [model.encode(patch) for patch in PATCHES]


def enumerate_matches(rows, evidence):
    counts = [[0, 0] for _ in rows[0][0]]
    total = 0
    for top, bottom in rows:
        if any(x is not None and x != y for x, y in zip(evidence, top + bottom)):
            continue
        total += 1
        for pair, code in zip(counts, top):
            pair[code] += 1
    return total, counts


class NeighborTests(unittest.TestCase):
    def test_only_the_matching_prototype_adapts(self):
        model = LocalRule()
        model.observe([(0.,) * 4, (.1,) * 4, (1.,) * 4], [(.2,) * 4, (1.,) * 4])
        low = model.encode((0.,) * 4)
        high = model.encode((1.,) * 4)
        self.assertNotEqual(low, high)
        for value in model.decode(low):
            self.assertAlmostEqual(value, .1)
        self.assertEqual(tuple(model.decode(high)), (1.,) * 4)
        self.assertEqual(model.predict([low, low, high]), [low, high])

    def test_forward_all_rules_and_both_discovery_orders(self):
        for rule in product(range(2), repeat=4):
            for reverse in (False, True):
                model, ids = observed(rule, reverse)
                self.assertEqual(sorted(ids), [0, 1])
                for bit, code in enumerate(ids):
                    self.assertEqual(tuple(model.decode(code)), PATCHES[bit])
                for bits in product(range(2), repeat=6):
                    row = [ids[b] for b in bits]
                    while len(bits) > 1:
                        bits = next_row(bits, rule)
                        row = model.predict(row)
                        self.assertEqual(row, [ids[b] for b in bits])

    def test_inverse_all_rules_and_partial_observations(self):
        for rule in product(range(2), repeat=4):
            for reverse in (False, True):
                model, ids = observed(rule, reverse)
                rows = [([ids[b] for b in bits], [ids[b] for b in next_row(bits, rule)])
                        for bits in product(range(2), repeat=3)]
                for evidence in product((None, 0, 1), repeat=5):
                    actual = model.complete(list(evidence[:3]), list(evidence[3:]))
                    self.assertEqual(actual, enumerate_matches(rows, evidence),
                                     (rule, reverse, evidence))

    def test_xor_anchor_and_contradiction(self):
        xor = (0, 1, 1, 0)
        model, ids = observed(xor, reverse=True)
        bits = [0, 1, 1, 0, 1, 0, 1] * 11
        below = [ids[b] for b in next_row(bits, xor)]
        known = [None] * len(bits)
        self.assertEqual(model.complete(known, below), (2, [[1, 1]] * len(bits)))
        known[38] = ids[bits[38]]
        expected = [[int(i == ids[b]) for i in range(2)] for b in bits]
        self.assertEqual(model.complete(known, below), (1, expected))
        known[-1] = ids[1 - bits[-1]]
        self.assertEqual(model.complete(known, below), (0, [[0, 0]] * len(bits)))

    def test_counts_beyond_machine_word(self):
        model, ids = observed((0, 0, 0, 0))
        total, counts = model.complete([None] * 100, [ids[0]] * 99)
        self.assertEqual(total, 2**100)
        self.assertEqual(counts, [[2**99, 2**99]] * 100)


if __name__ == "__main__":
    unittest.main()
