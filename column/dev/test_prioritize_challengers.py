from fractions import Fraction as F
from unittest import TestCase
from unittest.mock import patch

import prioritize_challengers as p


def ready(method="priority", cue="AB"):
    m = p.Learner(method)
    m.selection.t = 1
    m.losses[cue] = [F(3, 8), F(1, 2)]
    return m


class Tests(TestCase):
    def test_exact_threshold_inclusive(self):
        m = ready()
        self.assertEqual(m.error("EF")-m.error("AB"), F(1, 16))
        self.assertEqual(m.recruit("EF"), ["EF", "AB"])
        self.assertEqual(m.turn, "p")
        m.losses["AB"][0] += F(1, 2**80)
        self.assertEqual(m.recruit("EF"), ["EF", "DF"])
        self.assertEqual(m.turn, "r")

    def test_only_tied_rivals_in_reverse_order(self):
        m = ready()
        m.losses["BD"] = m.losses["AB"].copy()
        m.losses["AC"] = [F(0), F(0)]
        m.selection.top.remove("AC")
        self.assertEqual(m.recruit("EF"), ["EF", "BD"])

    def test_priority_turn_never_advances_cursor(self):
        m = ready()
        for i in range(4):
            m.selection.t = i
            wanted = ["DF", "AB", "DE", "AB"][i]
            self.assertEqual(m.recruit("EF"), ["EF", wanted])
            self.assertEqual(m.turn, "rprp"[i])

    def test_agreement_has_no_priority(self):
        m = ready("agreement")
        self.assertEqual(m.recruit("EF"), ["EF", "DF"])
        self.assertEqual(m.turn, "r")

    def test_deployed_and_rival_prelearning_errors(self):
        m = ready()
        m.banks["AB"][0].vote = 1
        self.assertEqual(m.predict("ABCDEF", [0]*6), 0)
        self.assertEqual(m.alternate, 1)
        self.assertEqual(m.diagnostic(), ("p", "AB", True, [5000, 4375, 4375, 4375]))
        m.feedback(0)  # Reported label 1.
        self.assertEqual(m.losses["AB"], [F(21, 64), F(1, 2)])
        self.assertEqual(m.losses["EF"], [F(9, 16), F(1, 2)])
        self.assertEqual(m.losses["BD"], [F(1, 2)]*2)
        self.assertEqual(m.selection.marks, {"AB": 2})
        self.assertEqual(m.leader(), "EF")

    def test_inactive_direction_waits_and_hidden_fallback_counts(self):
        m = ready()
        m.banks["AB"][0].live.clear()
        m.banks["AB"][0].lead = None
        m.predict("ABCDEF", [0]*6)
        self.assertEqual(m.pending[1][1][2], [])
        m.feedback(1)
        self.assertEqual(m.losses["AB"], [F(21, 64), F(1, 2)])
        m.predict("FEDCBA", [1]*6)
        m.feedback(0)
        self.assertEqual(m.losses["AB"], [F(21, 64), F(1, 2)])
        self.assertEqual(m.losses["EF"], [F(7, 16), F(9, 16)])

    def test_no_rival_after_retirement(self):
        m = ready()
        for c, banks in m.banks.items():
            if c != "EF":
                for bank in banks:
                    bank.live.clear()
        self.assertEqual(m.recruit("EF"), ["EF"])
        self.assertEqual(m.turn, ".")
        self.assertIsNone(m.rival)

    def test_seat_choice_does_not_see_current_inputs(self):
        for x, stream in [(0, "ABCDEF"), (1, "FEDCBA")]:
            m = ready()
            m.predict(stream, [x]*6)
            self.assertEqual([c for c, _, _ in m.pending[1]], ["EF", "AB"])
            self.assertLessEqual(sum(len(z) for _, _, z in m.pending[1]), 8)

    def test_one_external_bit(self):
        m = ready()
        with self.assertRaises(ValueError):
            m.feedback(0)
        with self.assertRaises(ValueError):
            m.predict("ABCDEF", [1]*7)
        m.predict("ABCDEF", [1]*6)
        for y in (2, -1, 0.5, None):
            with self.assertRaises(ValueError):
                m.feedback(y)
        self.assertEqual(m.error("EF"), F(1, 2))

    def test_timing_and_total_error_criteria(self):
        baseline = dict(errors=90, tail=50, case="alias", hidden=False, dose=0,
                        recovery=119, passed=True, at_shift="EF")
        for delay, extra, ok in [(64, 53, True), (65, 0, False), (64, 54, False)]:
            row = dict(baseline, errors=90+extra, recovery=delay)
            self.assertEqual(p.parent.compare(baseline, row)["passed"], ok)
        self.assertFalse(p.parent.compare(dict(baseline, recovery=50), dict(baseline, recovery=51))["passed"])

    def test_halt_and_blind_stage_admission_with_mock_data(self):
        for fail in ("original", "alias", "blind", None):
            def fake(case, seed, hidden, dose, method):
                b = int(method == "priority")
                passed = (case != fail and not (fail == "blind" and seed >= 2))
                return dict(case=case, hidden=hidden, dose=dose, passed=passed, errors=20,
                            tail=12-b, at_shift="EF", recovery=30-b), {}
            with patch.object(p, "train", side_effect=fake) as train:
                result, _ = p.experiment()
            n = {"original": 16, "alias": 32, "blind": 64, None: 64}[fail]
            self.assertEqual(train.call_count, n)
            self.assertEqual("blind_original" in result["gates"], n == 64)
            self.assertEqual("blind_shortcut" in result["gates"], n == 64)
