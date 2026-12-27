from unittest import TestCase
from unittest.mock import patch

import short_duels as s


class Tests(TestCase):
    def test_stickiness_and_lexical_fallback(self):
        control = s.Selector(["AB"], False)
        duel = s.Selector(["AB"], True)
        for item in (control, duel):
            item.update(["AB", "EF"], "EF", False, 1)
        self.assertEqual((control.first, duel.first), ("EF", "AB"))
        duel.update(["CD", "EF"], "EF", True, 0)
        self.assertEqual(duel.first, "EF")
        self.assertEqual(duel.marks, {})

    def test_only_pre_and_post_ties_count(self):
        q = s.Selector(["EF"], True)
        self.assertEqual(q.update(["EF", "AB"], "AB", True, 0), "hold")
        self.assertEqual(q.update(["EF", "AB"], "AB", True, 0), "win")
        self.assertEqual(q.update(["EF"], "AB", True, 0), "hold")
        self.assertEqual(q.marks, {})

    def test_agreement_loss_and_different_challengers(self):
        top = ["EF", "CD", "AB"]
        q = s.Selector(top, True)
        q.update(top, "AB", True, 0)
        q.update(top, "CD", True, 0)
        q.update(top, "AB", False, 0)
        self.assertEqual(q.marks, {"AB": 1, "CD": 2})
        self.assertEqual(q.update(top, "AB", True, 1), "loss")
        self.assertEqual(q.marks, {"CD": 2})
        self.assertEqual(q.update(top, "AB", True, 0), "win")
        self.assertEqual(q.update(top, "CD", True, 0), "promote")
        self.assertEqual((q.first, q.marks), ("CD", {}))

    def test_expiration_boundary(self):
        for span in (64, 65):
            top = ["EF", "AB"]
            q = s.Selector(top, True)
            q.update(top, "AB", True, 0)
            for _ in range(span-1):
                q.update(top, "AB", False, 1)
            event = q.update(top, "AB", True, 0)
            self.assertEqual(event, "promote" if span == 64 else "win")
            self.assertEqual(q.first, "AB" if span == 64 else "EF")

    def test_unchallenged_mark_lost_on_rank_change(self):
        q = s.Selector(["EF", "BC", "AB"], True)
        q.update(q.top, "AB", True, 0)
        q.update(["EF", "BC"], "BC", False, 1)
        self.assertEqual(q.marks, {})

    def test_pre_feedback_predictions_and_clock(self):
        m = s.Learner("duel")
        m.banks["DF"][0].vote = 1
        self.assertEqual(m.predict("ABCDEF", (0,)*6), 0)
        self.assertEqual(m.alternate, 1)
        self.assertEqual(m.leader(), "EF")
        with self.assertRaises(ValueError):
            m.feedback(2)
        self.assertEqual(m.selection.t, 0)
        self.assertEqual(m.feedback(0), "win")
        self.assertEqual(m.selection.marks, {"DF": 1})
        self.assertEqual(m.banks["DF"][0].vote, 2)
        self.assertEqual(m.banks["EF"][0].vote, 1)
        with self.assertRaises(ValueError):
            m.feedback(0)

    def test_dormant_receivers_and_query_limit(self):
        m = s.Learner("duel")
        with self.assertRaises(ValueError):
            m.predict("ABCDEF", (0,)*7)
        m.predict("ABCD...EF", (1,)*6)
        self.assertEqual([len(msg) for _, _, msg in m.pending[1]], [4, 4])
        m.feedback(1)
        self.assertEqual(sum(r.seen for d in m.banks.values() for b in d for r in b.receivers.values()), 8)
        self.assertEqual(m.banks["AB"][0].vote, 0)

    def test_nested_positions(self):
        for seed in (0, 1):
            clean, old, new = (s.flips(seed, n) for n in (0, 18, 36))
            self.assertEqual([len(clean), len(old), len(new)], [0, 18, 36])
            self.assertEqual(old, s.prior.corruptions(seed))
            self.assertTrue(old < new <= set(range(1, 1793)))

    def test_comparison_boundaries(self):
        a = dict(dose=0, case="alias", recovery=140, passed=True, at_shift="EF", errors=80, tail=60)
        b = dict(a, errors=133, recovery=64)
        self.assertTrue(s.compare(a, b)["passed"])
        self.assertFalse(s.compare(a, dict(b, recovery=65))["passed"])
        self.assertFalse(s.compare(a, dict(b, errors=134))["passed"])
        self.assertIsNone(s.compare(a, dict(b, at_shift="AB"))["faster"])
        self.assertFalse(s.compare(a, dict(b, at_shift="AB", recovery=None))["passed"])
        for dose in (18, 36):
            self.assertTrue(s.compare(a, dict(b, dose=dose, recovery=128))["passed"])
            self.assertFalse(s.compare(a, dict(b, dose=dose, recovery=129))["passed"])

    def test_each_dose_must_improve_for_confirmation(self):
        def fake(case, seed, hidden, dose, method):
            improves = method == "duel" and dose == 0
            return dict(case=case, dose=dose, passed=True, errors=50, tail=50-int(improves),
                        at_shift="EF", recovery=12), {}
        with patch.object(s, "train", side_effect=fake) as run:
            results, _ = s.experiment()
        self.assertEqual(run.call_count, 32)
        self.assertEqual(results["gates"]["shortcut"], {"passed": False, "tail_gains": {"0": 4, "18": 0}})

    def test_failed_original_stops(self):
        def fake(case, seed, hidden, dose, method):
            return dict(case=case, dose=dose, passed=not hidden, errors=50, tail=12,
                        at_shift="AB", recovery=0), {}
        with patch.object(s, "train", side_effect=fake) as run:
            results, _ = s.experiment()
        self.assertEqual(run.call_count, 16)
        self.assertEqual(list(results["gates"]), ["original"])
