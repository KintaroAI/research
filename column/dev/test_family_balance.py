"""C50 controls on miniature pools without archive access."""
from fractions import Fraction
from unittest import TestCase

from cue_reliability import Observation
from family_balance import balanced_order, novelty, paired


class Balance(TestCase):
    x = (1, -1, 0, 0, 0)
    flipped = (-2, 2, 0, 0, 0)
    y = (0, 3, 0, -1, -1)
    z = (1, 2, -1, 1, -2)

    def setUp(self):
        # The first Y has an ambiguous edit and should never consume a round.
        self.items = [dict(delta=d, usable=i != 0) for i, d in
                      enumerate([self.y, self.x, self.flipped, self.y, self.y,
                                 self.x, self.z, self.x])]
        self.order = list(range(len(self.items)))

    def test_scaled_reversed_and_exhausted_families(self):
        self.assertEqual(balanced_order(self.items, self.order), [1, 3, 6, 2, 4, 5, 7])
        self.assertEqual(balanced_order(self.items, self.order[::-1]), [7, 6, 4, 5, 3, 2, 1])

    def test_tie_uses_earliest_remaining_item(self):
        self.assertEqual(balanced_order(self.items, [1, 3, 4, 2, 5, 7]), [1, 3, 4, 2, 5, 7])

    def test_feedback_changes_forecast_only(self):
        def run(bit):
            trace = []

            def reveal(i):
                trace.append(i)
                return Observation(self.items[i]['delta'], bit)

            r = novelty(self.items, reveal, self.order, [self.x], budgets=(1, 4))
            self.assertEqual(trace, [1, 3, 6, 2])
            self.assertEqual(r['ids'], trace)
            self.assertEqual(r['scores'], [])
            self.assertEqual(r['points']['4']['inspected'], 8)
            self.assertEqual(r['points']['4']['evaluations'], 0)
            return r['points']['1']['forecasts']['1,-1,0,0,0'][0]

        self.assertGreater(run(1), run(0))

    def test_pair_direction_and_exact_ties(self):
        a = [dict(brier=Fraction(1, 4))]*4
        b = [dict(brier=Fraction(1, 4)+Fraction(x, 10**25)) for x in (0, 1, 1, -1)]
        self.assertEqual(paired(a, b), dict(wins=2, ties=1, losses=1))
