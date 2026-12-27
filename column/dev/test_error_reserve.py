from unittest import TestCase
from unittest.mock import patch

import error_reserve as e


def mature(n=16):
    r = e.Local(True)
    for i in range(n):
        r.teach(i % 4, int(i % 4 == 3))
    return r


class WarningTests(TestCase):
    def test_isolated_error_is_absorbed_after_16_clean_observations(self):
        r = mature()
        self.assertEqual(r.balance, 16)
        r.teach(0, 1)
        self.assertEqual((r.balance, r.minimum(), r.entries()), (0, 1, "0001"))
        self.assertTrue(r.priority()[0])
        self.assertIsNone(r.retired)

    def test_second_conflict_boundary(self):
        for gap, result in [(0, -16), (15, -1), (16, 0)]:
            r = mature()
            r.teach(0, 1)
            for _ in range(gap):
                r.teach(0, 0)
            r.teach(0, 1)
            self.assertEqual(r.balance, result)
            self.assertIsNone(r.retired)

    def test_warning_can_clear_without_erasure(self):
        r = mature(64)
        for _ in range(3):
            r.teach(0, 1)
            self.assertGreaterEqual(r.balance, -16)
        for _ in range(15):
            r.teach(0, 0)
            self.assertFalse(r.priority()[0])
        r.teach(0, 0)
        self.assertTrue(r.priority()[0])
        self.assertEqual(r.counts[0], [32, 3])
        self.assertEqual(r.minimum(), 3)

    def test_non_binary_rule_increments_m_without_repeating_a_patch(self):
        r = e.Local(True)
        for z in range(4):
            r.teach(z, 0)
        self.assertEqual((r.balance, r.minimum()), (-13, 1))

    def test_old_lifetime_threshold_is_unchanged(self):
        r = mature()
        other = e.prior.Votes()
        for j in range(16):
            other.teach(j % 4, int(j % 4 == 3))
        for _ in range(3):
            for item in [r, other]:
                item.teach(0, 1)
            self.assertEqual((r.counts, r.table, r.retired), (other.counts, other.table, other.retired))
        self.assertEqual(r.retired, "votes")
        with self.assertRaises(ValueError):
            r.teach(0, 0)

    def test_warning_changes_priority_only(self):
        for enabled in (False, True):
            bank = e.Bank(enabled)
            for x in [0, 0, 1]:
                bank.update([("56", 2)], x)
            self.assertEqual(bank.lead, "46" if enabled else "56")
            self.assertIn("56", bank.live)
            level = bank.receivers["56"].balance
            bank.update([("46", 1)], 1)
            self.assertEqual(bank.receivers["56"].balance, level)

    def test_flagged_challenger_still_gets_trials(self):
        net = e.Learner("reserve")
        for bank in net.banks["DF"]:
            for j in (0, 1):
                bank.update([(p, 0) for p in e.base.PAIRS], j)
        self.assertEqual(net.priority("DF"), (0, 0, 2, 0))
        net.predict("ABCDEF", (1,)*6)
        self.assertEqual([x[0] for x in net.pending[1]], ["EF", "DF"])
        self.assertEqual(sum(len(z) for _, _, z in net.pending[1]), 8)
        net.feedback(1)

    def test_invalid_state_and_feedback(self):
        m = e.Learner("reserve")
        with self.assertRaises(ValueError):
            m.predict("ABCDEF", (1,)*7)
        m.predict("ABCDEF", (1,)*6)
        with self.assertRaises(ValueError):
            m.feedback(-1)
        m.feedback(0)
        with self.assertRaises(ValueError):
            m.feedback(1)

    def test_warning_count_excludes_retired(self):
        results, events = e.changes(dict(x=[[2, 0, 16, 0, 0], [3, 1, 0, 1, 0], [4, 1, -16, 2, 0],
                                           [27, 0, 0, 2, 0], [30, 1, -16, 3, 1]]))
        self.assertEqual(results, dict(warnings=1, restored=1, absorbed=1, conflicts=3))
        self.assertEqual(events, {(4, "x")})

    def test_gates_and_stopping_without_seeing_any_stream(self):
        for fail in ("ordinary", "hidden", "early", "late", "match", "gain", None):
            def fake(case, seed, hidden, noisy, method):
                b = method == "reserve"
                extra = int(fail == "ordinary" and b)
                return dict(case=case, hidden=hidden, noisy=noisy, passed=not
                            (b and fail == "hidden" and hidden), lost={}, errors=110+extra,
                            recovery=60 if not b else 32+int(fail == "late"),
                            pre_switches=int(fail == "early"),
                            tail=(12-int(b and (fail != "gain" or noisy))) if case == "alias" else extra,
                            at_shift="AB" if b and fail == "match" and noisy else "EF"), {}
            with patch.object(e, "train", side_effect=fake) as train:
                results, _ = e.experiment()
            self.assertEqual(train.call_count, 16 if fail in ("ordinary", "hidden") else 32)
            self.assertEqual(all(g["passed"] for g in results["gates"].values()), fail is None)

    def test_gates_distinguish_error_allowance_and_hidden_tail(self):
        r = dict(case="original", hidden=True, errors=300, tail=65, passed=True, lost={"34": None})
        self.assertTrue(e.compare(r, dict(r, errors=353))["passed"])
        self.assertFalse(e.compare(r, dict(r, errors=354))["passed"])
        self.assertFalse(e.compare(r, dict(r, lost={"34": 19}))["passed"])
