from itertools import product
from unittest import TestCase
from unittest.mock import patch

import find_cue as prior
import sparse_discovery as s


class Tests(TestCase):
    def test_every_truth_table(self):
        kept = 0
        for table in product((0, 1), repeat=4):
            c = s.Receiver()
            for z in (2, 0, 3, 1):
                c.teach(z, table[z])
            if c.retired is None:
                kept += 1
                for bit in (1, 2):
                    self.assertTrue(any(table[i] != table[i ^ bit] for i in range(4)))
                self.assertEqual(c.priority(), (4, 4))
            else:
                self.assertEqual(c.retired, "partial")
        self.assertEqual(kept, 10)

    def test_conflict_before_or_after_completion(self):
        for count in (1, 2, 3, 4):
            c = s.Receiver()
            for i in range(count):
                c.teach(i, int(i == 3))
            c.teach(0, 0)
            self.assertIsNone(c.retired)
            c.teach(0, 1)
            self.assertEqual(c.retired, "conflict")
            with self.assertRaises(ValueError):
                c.teach(1, 0)

    def test_leader_then_rest(self):
        b = s.Bank()
        row = (0,)*6
        self.assertEqual(b.query(row, 4), [(p, 0) for p in ("56", "46", "45", "36")])
        b.update(b.query(row, 4), 0)
        self.assertEqual(b.query(row, 4), [(p, 0) for p in ("56", "35", "34", "26")])
        b.update([("46", 2)], 0)
        self.assertEqual(b.lead, "46")
        b.update([("46", 2)], 1)
        self.assertEqual(b.lead, "56")
        self.assertNotIn("46", b.live)

    def test_separate_majority_votes(self):
        b = s.Bank()
        for y in (1, 0):
            b.update([(p, 3) for p in b.live], y)
        self.assertFalse(b.live)
        self.assertEqual(b.query((1,)*6, 8), [])
        self.assertEqual(b.predict([]), 0)
        b.update([], 1)
        self.assertEqual(b.predict([]), 1)
        self.assertEqual(b.vote, 1)

    def test_known_patch_precedes_fallback(self):
        b = s.Bank()
        for y in (0, 1, 1):
            b.update([("56", y)], y)
        self.assertEqual(b.predict([("56", 0)]), 0)
        self.assertEqual(b.predict([("56", 3)]), 1)

    def test_only_active_receivers_update(self):
        for method, cues in (("challenge", ("EF", "DF")), ("greedy", ("EF",))):
            net = s.Learner(method)
            for y in (1, 0, 1, 1, 0):
                before = net.cells()
                guess = net.predict("F...ABCDE", (y, 0, 1, 0, 0, 1))
                self.assertEqual(before, net.cells())
                _, calls = net.pending
                if sum(entry[0] for banks in before.values() for _, tables in banks for entry in tables) == 0:
                    self.assertEqual(tuple(k for k, _, _ in calls), cues)
                net.feedback(int(guess == y))
                active = {(k, i): dict(messages) for k, i, messages in calls}
                for cue, banks in net.banks.items():
                    for side, b in enumerate(banks):
                        vote, tables = before[cue][side]
                        self.assertEqual(b.vote, vote+(2*y-1)*((cue, side) in active))
                        for p, (n, table, reason) in zip(s.PAIRS, tables):
                            r = b.receivers[p]
                            symbol = active.get((cue, side), {}).get(p)
                            if symbol is None:
                                self.assertEqual((n, table, reason), (r.seen, r.entries(), r.retired))
                            else:
                                self.assertEqual(r.seen, n+1)
                                self.assertTrue(r.table[symbol] == y or r.retired == "conflict")

    def test_one_bit_and_visible_inputs(self):
        m = s.Learner("challenge")
        with self.assertRaises(ValueError):
            m.feedback(1)
        with self.assertRaises(ValueError):
            m.predict("ABCDEF", (0,)*7)
        m.predict("ABCDEF", (0,)*6)
        with self.assertRaises(ValueError):
            m.predict("ABCDEF", (0,)*6)
        for bad in (None, True, -1, 2, (0, 1)):
            with self.assertRaises(ValueError):
                m.feedback(bad)
        m.feedback(1)
        with self.assertRaises(ValueError):
            m.feedback(1)

    def test_cyclic_challengers(self):
        net = s.Learner("challenge")
        self.assertEqual([net.recruit("EF")[1] for _ in range(28)], list(s.CUES[1:])*2)
        for key in s.CUES[1:]:
            for bank in net.banks[key]:
                bank.live.clear()
                bank.lead = None
        self.assertEqual(net.recruit("EF"), ["EF"])
        net.predict("ABCDEF", (0,)*6)
        self.assertEqual(len(net.pending[1][0][2]), 4)

    def test_challenger_lead_is_pre_observation(self):
        m = s.Learner("challenge")
        self.assertEqual(m.leader(), "EF")
        # A novel marker order and longer blanks cannot change the initial cue.
        for k in ("ABCDEF", "FEDCBA"):
            with patch.object(s.puzzle, "direction", wraps=s.puzzle.direction) as d:
                m.predict(prior.opening(k, prior.GAPS), (0,)*6)
                self.assertEqual(d.call_count, 2)
                self.assertEqual(m.pending[1][0][0], "EF")
                m.feedback(0)

    def test_alias_matches_exact_stream_elsewhere(self):
        for seed in (0, 1):
            src = list(prior.scenes(seed))
            self.assertEqual(list(s.scenes(seed, "original")), src)
            for i, ((order, gaps, x), (old, g, y)) in enumerate(zip(s.scenes(seed, "alias"), src, strict=True)):
                self.assertEqual((gaps, x), (g, y))
                if i >= 1280:
                    self.assertEqual(order, old)
                else:
                    self.assertEqual(order.index("A") < order.index("B"), order.index("E") < order.index("F"))
                    self.assertEqual([a for a in order if a not in "EF"], [a for a in old if a not in "EF"])
                for h in (True, False):
                    self.assertEqual(prior.target(order, x, h), prior.target(old, x, h))

    def test_audit_is_read_only_and_checks_ambiguity(self):
        net = s.Learner("greedy")
        for side, (pair, bank) in enumerate(zip(("12", "34"), net.banks["AB"])):
            for z in range(4):
                bank.update([(pair, z)], int(z == 3) ^ side)
        self.assertTrue(s.solved(net, False))
        before = net.cells()
        row, _ = s.audit(net, 128, False)
        self.assertEqual(row["hits"], [23040, 23040])
        self.assertFalse(row["passed"])
        self.assertEqual(net.cells(), before)

    def test_stop_before_alias(self):
        def fake(seed, case, hidden, policy):
            return dict(policy=policy, passed=hidden), {}
        with patch.object(s, "train", side_effect=fake) as run:
            result, data = s.experiment()
            self.assertEqual(run.call_count, 8)
            self.assertEqual(len(data), 8)
            self.assertEqual(result["passed"], {"original": False})
            self.assertIsNone(result["faster"])
