from itertools import product
from unittest import TestCase
from unittest.mock import patch

import repeated_patches as f


def prepare(counts, cls=f.Supported):
    pair = cls(True)
    for z, n in enumerate(counts):
        for _ in range(n):
            pair.teach(z, int(z == 3))
    return pair


class ProtectionTests(TestCase):
    def test_initial_priority_is_unchanged(self):
        for method in f.METHODS:
            net = f.learner(method)
            balances = [p.balance for dirs in net.banks.values() for b in dirs for p in b.receivers.values()]
            self.assertEqual(balances, [0]*450)
            net.predict("ABCDEF", [0]*6)
            self.assertEqual([c for c, _, _ in net.pending[1]], ["EF", "DF"])
            self.assertEqual(sum(len(messages) for _, _, messages in net.pending[1]), 8)
            net.feedback(0)

    def test_exactly_two_before_a_first_conflict(self):
        r = prepare([2]*4)
        r.teach(0, 1)
        self.assertEqual((r.minimum(), r.balance, r.entries()), (1, 0, "0001"))
        self.assertEqual(r.counts[0], [2, 1])

    def test_exclude_the_triggering_patch(self):
        for i in range(4):
            counts = [3]*4
            counts[i] = 1
            r = prepare(counts)
            r.teach(i, int(i != 3))
            self.assertEqual((r.minimum(), r.balance, r.table[i]), (1, -6, None))

    def test_all_counts_from_one_through_four(self):
        for counts in product(range(1, 5), repeat=4):
            a, b = prepare(counts), prepare(counts, f.parent.Local)
            for pair in (a, b):
                pair.teach(0, 1)
            self.assertEqual(a.balance, 0 if min(counts)>=2 else b.balance)
            self.assertEqual(a.counts, b.counts)
            self.assertEqual(a.entries(), b.entries())
            self.assertEqual(a.retired, b.retired)

    def test_second_drop_loses_priority(self):
        p = prepare([3]*4)
        p.teach(2, 1)
        self.assertTrue(p.priority()[0])
        p.teach(2, 1)
        self.assertFalse(p.priority()[0])
        self.assertEqual((p.balance,p.minimum()),(-16,2))
        p.teach(1, 1)
        self.assertEqual(p.retired, "votes")

    def test_no_late_eligibility(self):
        p = prepare([1,2,2,2])
        p.teach(0, 1)
        self.assertLess(p.balance, 0)
        for z in range(4):
            p.teach(z, int(z==3))
        p.teach(1, 1)
        self.assertEqual(p.balance, -16)
        self.assertEqual(p.minimum(), 2)

    def test_mature_matches_reserve(self):
        for counts in [(4,4,4,4), (7,6,3,0), (1,2,3,10), (16,12,8,4)]:
            a, b = prepare(counts), prepare(counts, f.parent.Local)
            for symbol in [0,1,2]:
                for r in (a, b):
                    r.teach(symbol, 1)
                self.assertEqual(a.__dict__, b.__dict__)

    def test_shortcut_classification_and_noncorrupt_protection(self):
        keys = ["AB012","AB134","EF012","EF134","BC012","DF134"]
        ledger = {key:[[i+1, 2*(i%4), i+1, 0, 0] for i in range(8)] for key in keys}
        first = {k:[j,8,int(k=="AB134")] for k,j in zip(keys,(50,43,34,43,1281,9))}
        scores = f.coverage(ledger, first, {43}, "supported", True)
        self.assertEqual(scores["AB134"], [[2]*4,"AB",True,True])
        self.assertEqual(scores["EF134"], [[2]*4,"EF",True,True])
        self.assertEqual(scores["EF012"], [[2]*4,"other",False,True])
        self.assertEqual(scores["BC012"], [[2]*4,"other",False,True])
        first["EF134"][0] = 1281
        self.assertEqual(f.coverage(ledger, first, {43}, "reserve", False)["EF134"], [[2]*4,"other",False,False])

    def test_invalid_external_data(self):
        net = f.learner("supported")
        with self.assertRaises(ValueError):
            net.predict("ABCDEF", [1]*7)
        net.predict("ABCDEF", [1]*6)
        with self.assertRaises(ValueError):
            net.feedback(-1)
        net.feedback(1)
        with self.assertRaises(ValueError):
            net.feedback(1)

    def test_unmatched_start_cannot_claim_speed(self):
        a = dict(case="alias", hidden=False, errors=50, tail=40, passed=True, lost={}, pre_switches=0,
                 at_shift="EF", recovery=100)
        self.assertIsNone(f.parent.compare(a, dict(a, recovery=0, at_shift="AB"))["faster"])
        self.assertTrue(f.parent.compare(a, dict(a, recovery=32, errors=103))["passed"])
        self.assertEqual(f.parent.compare(a, dict(a, recovery=33, errors=104))["failures"],
                         ["total", "deadline"])

    def test_gates_without_accessing_real_scenes(self):
        for stop in range(5):
            def fake(case, seed, hidden, noisy, method):
                stage = 2*(seed >= 2)+int(case == "alias")
                b = method == "supported"
                fails = b and stage == stop and hidden and noisy
                # Deliberately poor Reserve results cannot change gate decisions.
                row = dict(case=case, hidden=hidden, noisy=noisy, lost={}, passed=method != "reserve",
                           errors=100+54*int(fails), tail=(3-int(b)) if case=="alias" else 0,
                           recovery=32 if b else 90, pre_switches=0, at_shift="EF",
                           selected="EF134", history=dict(leader="EF", hits="1"))
                return row, dict(messages=[])
            with patch.object(f, "train", side_effect=fake) as train:
                result, _ = f.experiment()
            self.assertEqual(train.call_count, 24*min(4, stop+1))
            self.assertEqual(all(g["passed"] for g in result["gates"].values()), stop == 4)
            if stop < 2:
                self.assertTrue(all(c.args[1] < 2 for c in train.call_args_list))
