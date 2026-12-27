from itertools import product
from unittest import TestCase
from unittest.mock import patch

import noisy_feedback as n


class Tests(TestCase):
    def test_all_boolean_tables(self):
        self.assertEqual(len(n.FUNCTIONS), 10)
        for labels in product(range(2), repeat=4):
            r = n.Votes()
            for p, y in enumerate(labels):
                r.teach(p, y)
            used = [any(labels[i] != labels[i ^ mask] for i in range(4)) for mask in (1, 2)]
            self.assertEqual(r.minimum() == 0, all(used))
            self.assertEqual(r.priority(), (4, 4))
            self.assertIsNone(r.retired)

    def test_count_cost_equals_enumerated_losses(self):
        import random
        rng = random.Random(113)
        for i in range(60):
            r = n.Votes()
            rows = []
            for j in range(24):
                rows.append((rng.randrange(4), rng.randrange(2)))
                r.teach(*rows[-1])
                best = min(sum(rule[x] != y for x, y in rows) for rule in n.FUNCTIONS)
                self.assertEqual(best, r.minimum())
                self.assertEqual(bool(r.retired), best >= 3)
                if r.retired:
                    break

    def test_floor_at_observation_32(self):
        for size in (31, 32):
            r = n.Votes()
            for j in range(size-3):
                r.teach(3, 1)
            for _ in range(3):
                r.teach(3, 0)
            self.assertEqual(r.minimum(), 3)
            self.assertEqual(bool(r.retired), size == 31)
            if size == 32:
                r.teach(3, 0)
            with self.assertRaises(ValueError):
                r.teach(3, 1)

    def test_ties_blank_and_correctable(self):
        b = n.VoteBank()
        p = "56"
        b.update([(p, 2)], 0)
        b.update([(p, 2)], 1)
        self.assertEqual(b.receivers[p].entries(), "....")
        b.update([(p, 3)], 1)
        self.assertEqual(b.predict([(p, 2)]), 1)
        b.update([(p, 2)], 0)
        self.assertEqual(b.predict([(p, 2)]), 0)
        self.assertEqual(b.receivers[p].priority(), (2, 4))

    def test_any_complete_survivor_counts(self):
        b = n.VoteBank()
        for i in range(4):
            b.update([("56", i)], 0)
        self.assertFalse(b.complete())
        for i in range(4):
            b.update([("12", i)], int(i == 3))
        self.assertEqual(b.lead, "56")
        self.assertTrue(b.complete())
        b.update([("12", 3)], 0)
        self.assertFalse(b.complete())

    def test_partial_retirement(self):
        r = n.Votes()
        for _ in range(3):
            for i in range(4):
                r.teach(i, 0)
        self.assertEqual((r.seen, r.retired), (12, "votes"))

    def test_protection_and_no_hidden_input(self):
        for method in n.METHODS:
            net = n.learner(method)
            with self.assertRaises(ValueError):
                net.predict("ABCDEF", (0,)*7)
            self.assertEqual(net.predict("ABCDEF", (0,)*6), 0)
            with self.assertRaises(ValueError):
                net.feedback(2)
            net.feedback(0)
            self.assertEqual(net.predict("ABCDEF", (0,)*6), 1)
            net.feedback(0)
            self.assertEqual(bool(net.banks["EF"][0].receivers["56"].retired), method == "immediate")
            self.assertEqual(net.banks["AB"][1].vote, 0)

    def test_only_active_channels_get_inferred_outcome(self):
        net = n.learner("votes")
        net.predict("FEDCBA", (1, 0, 1, 0, 1, 0))
        net.feedback(0)
        self.assertEqual(sum(r.seen for banks in net.banks.values() for b in banks
                             for r in b.receivers.values()), 8)
        self.assertEqual(sum(b.vote for banks in net.banks.values() for b in banks), 2)
        for cue in ("EF", "DF"):
            r = net.banks[cue][1].receivers["56"]
            self.assertEqual(r.counts[2], [0, 1])

    def test_collapse_fallback(self):
        net = n.learner("votes")
        for banks in net.banks.values():
            for b in banks:
                b.live.clear()
                b.lead = None
        self.assertEqual(net.leader(), "EF")
        self.assertEqual(net.predict("FEDCBA", (0,)*6), 0)
        self.assertEqual(net.pending[1], [("EF", 1, [])])
        net.feedback(0)
        self.assertEqual(net.predict("FEDCBA", (0,)*6), 1)

    def test_flips(self):
        for seed in (0, 1):
            flips = n.corruptions(seed)
            self.assertEqual(len(flips), 18)
            self.assertTrue(all(1 <= x <= 1792 for x in flips))
            self.assertEqual(flips, n.corruptions(seed))
        self.assertNotEqual(n.corruptions(0), n.corruptions(1))

    def test_complete_but_wrong_table_fails_stability(self):
        m = n.learner("votes")
        for d, p in zip(m.banks["AB"], ("12", "34")):
            for i in range(4):
                d.update([(p, i)], int(i != 3))
        self.assertEqual(m.leader(), "AB")
        self.assertFalse(n.correct_structure(m, False))
        self.assertFalse(n.correct_structure(m, True))

    def test_first_gate(self):
        for fail in ("clean", "noisy", None):
            def fake(seed, case, hidden, method, noisy):
                ok = method == "votes" and (fail is None or noisy != (fail == "noisy"))
                return dict(case=case, method=method, success=ok), {}
            with patch.object(n, "train", side_effect=fake) as mocked:
                result, _ = n.experiment()
            self.assertEqual(result["gates"]["original"], fail is None)
            self.assertEqual(mocked.call_count, 32 if fail is None else 16)
