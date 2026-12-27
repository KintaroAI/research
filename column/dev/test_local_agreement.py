from fractions import Fraction as F
from unittest import TestCase
from unittest.mock import patch

import local_agreement as a


class Tests(TestCase):
    def test_exact_smoothing(self):
        self.assertEqual(a.score([[0, 0]]*4), F(1, 2))
        self.assertEqual(a.score([[1, 0], [1, 0], [0, 1], [0, 1]]), F(7, 12))
        self.assertEqual(a.score([[4, 0]]*3+[[0, 4]]), F(5, 6))
        self.assertEqual(a.score([[3, 3]]*4), F(1, 2))

    def test_equal_weight_to_rare_patch(self):
        self.assertEqual(a.score([[1000, 0], [0, 2], [1, 0], [1, 0]]),
                         (F(1001, 1002)+F(3, 4)+2*F(2, 3))/4)

    def test_incomplete_can_win(self):
        net = a.learner("agreement")
        b = net.banks["AB"][0]
        for z, y in [(0, 0), (1, 0), (2, 0), (3, 1), (3, 0), (3, 1)]:
            b.update([("56", z)], y)
        for z, y in [(0, 0), (1, 0), (3, 1)]*3:
            b.update([("12", z)], y)
        self.assertEqual(b.lead, "12")
        self.assertTrue(b.complete())
        self.assertEqual(b.receivers["12"].entries(), "00.1")
        b.vote = 1
        self.assertEqual(b.predict([("12", 2)]), 1)
        self.assertEqual(b.receivers["12"].entries(), "00.1")

    def test_known_case_from_prior_study(self):
        truth = [[1, 0], [4, 0], [2, 0], [0, 6]]
        other = [[5, 0], [4, 0], [1, 0], [1, 2]]
        self.assertGreater(a.score(truth), a.score(other))

    def test_cached_value_and_retirement_unchanged(self):
        b, c = a.Local(), a.prior.Votes()
        for i in range(12):
            for r in (b, c):
                r.teach(i % 4, 1)
            self.assertEqual((b.entries(), b.retired, b.seen), (c.entries(), c.retired, c.seen))
            if not b.retired:
                self.assertEqual(b.value, a.score(b.counts))
        self.assertEqual(b.evaluations, 11)
        self.assertEqual(b.retired, "votes")

    def test_ties_fall_back_to_spatial_priority(self):
        b = a.learner("agreement").banks["AB"][0]
        b.update([("12", 1), ("56", 3)], 1)
        self.assertEqual(b.lead, "56")
        b.update([("12", 1)], 0)
        b.update([("12", 1)], 1)
        self.assertEqual(b.lead, "56")
        b.update([("12", 1)], 1)
        self.assertEqual(b.lead, "12")

    def test_only_active_pairs_rescored(self):
        m = a.learner("agreement")
        with self.assertRaises(ValueError):
            m.predict("FEDCBA", (1,)*7)
        m.predict("ABCDEF", (0,)*6)
        with self.assertRaises(ValueError):
            m.feedback(2)
        m.feedback(0)
        for _ in range(3):
            a.inspect_bank(m, False)
            m.top()
        self.assertEqual(sum(r.evaluations for d in m.banks.values()
                             for b in d for r in b.receivers.values()), 8)

    def test_snapshot_and_selected_bank(self):
        m = a.learner("agreement")
        before = a.inspect_bank(m, False)
        m.banks["AB"][0].update([("12", 1)], 1)
        self.assertEqual(before["counts"]["12"][1], [0, 0])
        self.assertEqual(a.selected_quality(m, False, 0), (0, 1))
        self.assertEqual(a.selected_quality(m, True, 0), (1, 1))
        self.assertEqual(a.inspect_bank(m, True)["truth"], "34")

    def test_strict_speed_condition_for_visible_clean_only(self):
        row = dict(dose=0, case="alias", hidden=False, passed=True, errors=20,
                   tail=10, at_shift="EF", recovery=40)
        self.assertFalse(a.compare(row, row)["passed"])
        self.assertTrue(a.compare(row, dict(row, recovery=39))["passed"])
        self.assertTrue(a.compare(row, dict(row, at_shift="AB"))["passed"])
        self.assertFalse(a.compare(row, dict(row, recovery=65, at_shift="AB"))["passed"])

    def test_stopping_and_dose_specific_gain(self):
        for fail in ("original", "shortcut", None):
            def fake(case, seed, hidden, dose, method):
                b = method == "agreement"
                good = fail != "original" or seed == 0
                gain = int(b and (fail != "shortcut" or dose == 0))
                return dict(case=case, hidden=hidden, dose=dose, passed=good, errors=20,
                            tail=12-gain, at_shift="EF", recovery=30-int(b)), {}
            with patch.object(a, "train", side_effect=fake) as call:
                results, _ = a.experiment()
            self.assertEqual(call.call_count, {"original": 16, "shortcut": 32, None: 48}[fail])
            self.assertEqual("confirm" in results["gates"], fail is None)
