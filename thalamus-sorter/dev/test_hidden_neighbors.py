"""CPU checks of anonymous wiring and packed histories against explicit rows."""

from collections import Counter
import itertools
import math
import random
import unittest

import hidden_neighbors as hn


def explicit_fit(rows, target, candidates):
    result = None
    for a, b in itertools.combinations(candidates, 2):
        codes = [2 * row[a] + row[b] for row in rows]
        ones = Counter(code for code, t in zip(codes, target) if t)
        zeros = Counter(code for code, t in zip(codes, target) if not t)
        bits = [int(ones[i] > zeros[i]) for i in range(4)]
        errors = sum(bits[k] != t for k, t in zip(codes, target))
        proposal = errors, a, b, sum(t << i for i, t in enumerate(bits))
        if result is None or proposal < result:
            result = proposal
    return result


def explicit_r(xs, ys):
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    a = sum((x - mx) ** 2 for x in xs)
    b = sum((y - my) ** 2 for y in ys)
    xy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return xy / math.sqrt(a * b) if a * b else 0.


class TestHidden(unittest.TestCase):
    def test_truth_tables_and_scoring(self):
        rows = list(itertools.product(range(2), repeat=3))
        values = [sum(s << i for i, s in enumerate(row)) for row in rows]
        x = hn.pack(values, 3)
        for pattern in range(256):
            target = [(pattern >> i) & 1 for i in range(8)]
            expected = explicit_fit(rows, target, range(3))
            model = hn.choose(x, pattern, 8, range(3))
            self.assertEqual((model["mistakes"], *model["pair"], model["table"]), expected)
            prediction = hn.predict(model, x, 8)
            self.assertEqual((pattern ^ prediction).bit_count(), expected[0])
        # No observations of 01 or 11. Equal votes at 00 also map to zero.
        self.assertEqual(hn.choose([12, 0], 13, 4, range(2))["table"], 4)

    def test_pearson(self):
        rng = random.Random(29)
        for n in (8, 32, 128, 256):
            for _ in range(12):
                x, y = rng.getrandbits(n), rng.getrandbits(n)
                xs = [(x >> i) & 1 for i in range(n)]
                ys = [(y >> i) & 1 for i in range(n)]
                self.assertAlmostEqual(hn.pearson(x, y, n), explicit_r(xs, ys))
            self.assertEqual(hn.pearson(0, x, n), 0.)
            self.assertEqual(hn.pearson((1 << n) - 1, y, n), 0.)

    def test_lookup_is_anonymous(self):
        # Exact empirical XOR with independent fair input. All correlations vanish.
        x = hn.pack(list(range(16)), 4)
        y = x[1] ^ x[3]
        self.assertTrue(all(hn.pearson(z, y, 16) == 0 for z in x))
        self.assertEqual(hn.shortlist(x, y, 16, "single", None), (0, 1))
        for order in itertools.permutations(range(4)):
            rearranged = [x[i] for i in order]
            model, = hn.fit(rearranged, [y], 16, "full", [None])
            self.assertEqual({order[i] for i in model["pair"]}, {1, 3})
            self.assertEqual(hn.predict(model, rearranged, 16), y)

    def test_subset(self):
        s = sum(1 << k for k in (0, 7, 8, 127, 128, 132, 135, 136, 192, 255))
        self.assertEqual(hn.subset(s, 16), sum(1 << k for k in (0, 7, 8, 12, 15)))
        self.assertEqual(hn.subset(s, 256), s)

    def test_split_and_constant_signals(self):
        # Balanced panels cancel after pooling. Only senders 8 and 9 have a signal.
        x = [0] * 8 + [0b11000011, 0b00111100]
        target = 0b00110011
        self.assertEqual(hn.shortlist(x, target, 8, "pooled", None), tuple(range(8)))
        self.assertEqual(hn.shortlist(x, target, 8, "split", None), (0, 1, 2, 3, 4, 5, 8, 9))

    def test_data_separation(self):
        streams, pools = hn.generate()
        self.assertEqual(len(pools), hn.WIDTH)
        self.assertTrue(all(len(set(p)) == 8 for p in pools))
        self.assertEqual(streams["fair"]["train"][0], streams["and"]["train"][0])
        self.assertEqual(streams["fair"]["test"], streams["varying"]["test"])
        self.assertIsNone(streams["noise"]["parents"])
        parents = streams["and"]["parents"]
        self.assertEqual(Counter(i for pair in parents for i in pair),
                         Counter({i: 2 for i in range(hn.WIDTH)}))
        for task, data in streams.items():
            inputs = set()
            for stage, n in (("train", 256), ("test", hn.TEST)):
                x, y = data[stage]
                for t in range(n):
                    row = tuple((v >> t) & 1 for v in x)
                    self.assertNotIn(row, inputs)
                    inputs.add(row)
                    if task != "noise":
                        actual = [(v >> t) & 1 for v in y]
                        if task == "and":
                            expected = [row[a] & row[b] for a, b in parents]
                        else:
                            expected = [int(row[a] != row[b]) for a, b in parents]
                        self.assertEqual(actual, expected)

    def test_stop(self):
        reference = {t: dict(exact=64, hits=32768) for t in hn.TASKS}
        hn.reference_gate(reference)
        reference["fair"]["exact"] = 62
        self.assertRaises(RuntimeError, hn.reference_gate, reference)
        reference["fair"]["exact"] = 64
        reference["noise"]["hits"] = 35000
        self.assertRaises(RuntimeError, hn.reference_gate, reference)


if __name__ == "__main__":
    unittest.main()
