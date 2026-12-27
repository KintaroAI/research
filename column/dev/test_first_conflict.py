from unittest import TestCase
from unittest.mock import patch

import first_conflict as f


def get_pair(net):
    return net.banks["EF"][1].receivers["34"]


def teach(net, count):
    pair = get_pair(net)
    for t in range(count):
        pair.teach(t % 4, int(t % 4 == 3))
    return pair


class StartingBalanceTests(TestCase):
    def test_all_450_start_ready(self):
        for method, start in [("votes", 0), ("reserve", 0), ("full", 16)]:
            net = f.learner(method)
            levels = [p.balance for dirs in net.banks.values() for b in dirs for p in b.receivers.values()]
            self.assertEqual(levels, [start]*450)
            self.assertEqual(net.leader(), "EF")
            net.predict("ABCDEF", [0]*6)
            self.assertEqual([c for c, _, _ in net.pending[1]], ["EF", "DF"])
            self.assertEqual(sum(len(messages) for _, _, messages in net.pending[1]), 8)
            net.feedback(0)
            self.assertEqual(get_pair(net).balance, start)

    def test_new_and_mature_thresholds(self):
        full, reserve = f.learner("full"), f.learner("reserve")
        for n, key in zip((1, 4, 12, 15, 16, 31, 96), f.base.PAIRS):
            a, b = [m.banks["EF"][0].receivers[key] for m in (full, reserve)]
            for r in [a, b]:
                for j in range(n):
                    r.teach(j % 4, int(j % 4 == 3))
                r.teach(0, 1)
            self.assertEqual((a.balance, b.balance), (0, min(0, n-16)))
            self.assertEqual((a.counts, a.table, a.retired), (b.counts, b.table, b.retired))

    def test_rise_without_repeated_patch_also_absorbed(self):
        a, b = [get_pair(f.learner(m)) for m in ("full", "reserve")]
        for r in [a, b]:
            for z in range(4):
                r.teach(z, 0)
        self.assertEqual((a.balance, b.balance, a.minimum()), (0, -13, 1))

    def test_second_conflict_can_remove_priority(self):
        r = teach(f.learner("full"), 12)
        r.teach(0, 1)
        self.assertTrue(r.priority()[0])
        r.teach(0, 1)
        self.assertFalse(r.priority()[0])
        self.assertEqual((r.balance, r.entries(), r.retired), (-16, "0001", None))
        r.teach(0, 1)
        self.assertEqual(r.retired, "votes")
        with self.assertRaises(ValueError):
            r.teach(0, 1)

    def test_full_matches_first_conflict_floor(self):
        for n in (3, 12, 16, 32):
            a, b = (teach(f.learner(m), n) for m in ("full", "reserve"))
            for z, y in [(0, 1), (2, 0), (3, 1), (0, 1)]+[(2, 0)]*20:
                if a.retired:
                    break
                previous = b.minimum()
                for r in [a, b]:
                    r.teach(z, y)
                if previous == 0 and b.minimum():
                    b.balance = max(0, b.balance)
                self.assertEqual(a.__dict__, b.__dict__)

    def test_invalid_external_data(self):
        net = f.learner("full")
        with self.assertRaises(ValueError):
            net.predict("ABCDEF", [1]*7)
        net.predict("ABCDEF", [1]*6)
        with self.assertRaises(ValueError):
            net.feedback(-1)
        net.feedback(1)
        with self.assertRaises(ValueError):
            net.feedback(1)

    def test_correct_pair_depends_on_hidden_direction(self):
        events = [[4, 0, 16, 0, 0], [7, 1, 0, 1, 0], [19, 0, 1, 1, 0]]
        ledger = dict(AB012=events, AB134=events, EF134=events, AB156=events[:1])
        for hidden in (False, True):
            self.assertEqual(f.first_conflicts(ledger, hidden),
                             dict(AB012=[7, 1, int(not hidden)], AB134=[7, 1, 1], EF134=[7, 1, 0]))

    def test_different_queries_can_precede_different_outputs(self):
        a = dict(selected="AB012AB012AB012", history=dict(leader="ABABAB", hits="101"))
        b = dict(selected="AB012AB013AC014", history=dict(leader="ABABAC", hits="101"))
        p, q = dict(messages=["12", "12", "12"]), dict(messages=["13", "13", "14"])
        self.assertEqual(f.differences(a,b,p,q), dict(query=1, pair=2, cue=3, guess=None))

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
                b = method == "full"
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
