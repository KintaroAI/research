"""Pre-run checks for the ts-00030 schedules, score and thresholds."""

import itertools
import random
import unittest

from test_hidden_neighbors import explicit_r
import unknown_timing as u


class TimingChecks(unittest.TestCase):
    def test_transition_counter_is_streamable(self):
        for x, y in itertools.product(range(64), repeat=2):
            previous, hits = None, 0
            for t in range(6):
                agree = (x >> t) % 2 == (y >> t) % 2
                hits += previous is not None and previous == agree
                previous = agree
            self.assertEqual(u.persistence(x, y, 6), hits / 5)
            self.assertEqual(u.persistence(x, y ^ 63, 6), hits / 5)

    def test_windows_from_scalar_rows(self):
        rng = random.Random(30)
        a = [rng.getrandbits(1) for _ in range(u.N)]
        b = [rng.getrandbits(1) for _ in range(u.N)]
        x = sum(bit << t for t, bit in enumerate(a))
        y = sum(bit << t for t, bit in enumerate(b))
        for width in (u.N, *u.WINDOWS):
            method = "pool" if width == u.N else f"w{width}"
            expected = sum(abs(explicit_r(a[i:i+width], b[i:i+width]))
                           for i in range(0, u.N, width)) * width / u.N
            self.assertAlmostEqual(u.adaptive_inputs([x], [y], method)[0][0], expected)

    def test_schedule_and_pairing(self):
        for seed in u.SEEDS:
            streams = u.recordings(seed)
            groups = {}
            for key, rec in streams.items():
                group, _, version = key.partition("-")
                if rec.regime:
                    states = rec.regime
                    self.assertEqual(len(states), u.N)
                    self.assertEqual(states.count("1") * 100, int(group) * u.N)
                    if version != "shuffle":
                        boundaries = [i for i in range(1, u.N) if states[i-1] != states[i]]
                        self.assertTrue(all(t % 2 == 1 for t in boundaries))
                        self.assertEqual(len(boundaries), u.N // int(version))
                        self.assertNotEqual(len(set(b-a for a, b in zip(boundaries, boundaries[1:]))), 1)
                self.assertEqual(sorted(rec.row_ids), list(range(u.N)))
                self.assertEqual(rec.test[0], streams["fair"].test[0])
                if group in ("50", "75"):
                    self.assertEqual(rec.test, streams["fair"].test)
                # Re-sort both sender and receiver rows using their source IDs. Check
                # that every input-result pair is identical within its collection.
                paired = [None] * u.N
                histories = rec.inputs + rec.results
                for t, source_id in enumerate(rec.row_ids):
                    paired[source_id] = bytes((v >> t) & 1 for v in histories)
                self.assertEqual(groups.setdefault(group, paired), paired)

    def test_ties_and_budget(self):
        inputs = [0] * u.WIDTH
        for method in u.METHODS:
            decision, = u.fit(inputs, [0], method)
            self.assertEqual(decision["offered"], list(range(8)))
            self.assertEqual(decision["pair"], [0, 1])
            self.assertEqual(decision["table"], 0)

    def test_pass_criteria(self):
        results = {}
        for duty in u.DUTIES:
            for length in (*u.LENGTHS, "shuffle"):
                results[f"{duty}-{length}"] = {
                    "persist": {"exact": 50, "hits": u.WIDTH * u.TEST},
                    "w32": {"exact": 50, "hits": u.WIDTH * u.TEST},
                    "pool": {"exact": 17 if duty == 50 else 58},
                }
        results["50-shuffle"]["persist"]["exact"] = 18
        results["50-16"]["persist"]["hits"] = u.WIDTH * u.TEST // 2
        results["75-64"]["pool"]["exact"] = 59
        g = u.gates(results)
        self.assertEqual(g["50"]["persist"], [4, 64, 128])
        self.assertEqual(g["50"]["w32"], [])
        self.assertEqual(g["75"]["persist"], [4, 16, 128])
        self.assertEqual(g["75"]["w32"], [4, 16, 128])


if __name__ == "__main__":
    unittest.main()
