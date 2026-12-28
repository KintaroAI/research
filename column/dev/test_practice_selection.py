"""C49 controls with fabricated evidence only."""
from fractions import Fraction
from unittest import TestCase

from cue_reliability import Observation, fit
from practice_selection import disagreement, query


class Selection(TestCase):
    same = (1, 1, 0, 0, 0)
    split = (1, -1, 0, 0, 0)

    def test_known_variance(self):
        self.assertEqual(disagreement(self.same, fit([])), 0)
        model = fit([Observation(self.same, 1)])
        self.assertEqual(disagreement(self.same, model), Fraction(1, 162))
        self.assertEqual(disagreement(self.split, model), Fraction(1, 108))
        self.assertEqual(disagreement(tuple(-v for v in self.split), model), Fraction(1, 108))

    def trace(self, policy, bits=(1, 0, 1, 1, 1)):
        items = [dict(usable=i != 3, delta=d) for i, d in
                 enumerate((self.same, self.split, self.same, self.split, self.split))]
        trace = []

        def reveal(i):
            self.assertTrue(items[i]['usable'])
            self.assertNotIn(i, trace)
            trace.append(i)
            return Observation(items[i]['delta'], bits[i])

        result = query(items, reveal, [3, 2, 0, 4, 1], [self.same], policy, budgets=(1, 2, 4))
        self.assertEqual(result['ids'], trace)
        return result

    def test_same_first_then_separate(self):
        random = self.trace('Random')
        active = self.trace('Disagreement')
        self.assertEqual(random['ids'], [2, 0, 4, 1])
        self.assertEqual(active['ids'][:2], [2, 4])
        self.assertEqual(active['scores'][:2], [0, Fraction(1, 108)])
        self.assertEqual(random['points']['4']['forecasts'], active['points']['4']['forecasts'])
        self.assertEqual(random['points']['4']['weights'], active['points']['4']['weights'])

    def test_screening_and_scoring_costs(self):
        random = self.trace('Random')['points']
        active = self.trace('Disagreement')['points']
        self.assertEqual([random[b]['inspected'] for b in random], [2, 3, 5])
        self.assertEqual(random['4']['evaluations'], 0)
        self.assertEqual([active[b]['inspected'] for b in active], [5, 5, 5])
        self.assertEqual([active[b]['evaluations'] for b in active], [2, 4, 7])

    def test_unasked_answers_cannot_change_prefix(self):
        a = self.trace('Disagreement')
        b = self.trace('Disagreement', (0, 1, 1, 0, 1))
        self.assertEqual(a['points']['2'], b['points']['2'])
        self.assertEqual(a['ids'][:3], b['ids'][:3])
