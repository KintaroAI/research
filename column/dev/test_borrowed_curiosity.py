"""C51 controls on small, artificial examples."""
from fractions import Fraction
from unittest import TestCase

from borrowed_curiosity import borrow, comparisons, exchange, follow, overlap
from cue_reliability import Observation


class Exchange(TestCase):
    x = (1, 1, 0, 0, 0)
    y = (1, -1, 0, 0, 0)

    def test_recipient_sees_only_queried_answers(self):
        trace = []

        def reveal(i):
            trace.append(i)
            return Observation(self.x, 1)

        donor = dict(ids=[4, 2], points={'1': dict(inspected=8, evaluations=2),
                                        '2': dict(inspected=8, evaluations=3)})
        result = borrow(donor, reveal, [self.x], (1, 2))
        self.assertEqual(trace, [4, 2])
        self.assertEqual(result['points']['2']['evaluations'], 3)
        self.assertEqual(result['points']['2']['forecasts']['1,1,0,0,0'][0], Fraction(3, 5))
        self.assertEqual(result['points']['1']['forecasts']['1,1,0,0,0'][0], Fraction(5, 9))
        self.assertEqual(result['scores'], [])

    def test_repeated_question_rejected(self):
        with self.assertRaises(AssertionError):
            follow([0, 0], self.fail, [self.x], (2,))

    def test_identical_feedback_matches_own_path(self):
        items = [dict(usable=True, delta=d) for d in (self.x, self.y, self.x, self.y)]

        def reveal(i):
            return Observation(items[i]['delta'], i % 2)

        run = exchange(items, reveal, reveal, list(range(4)), [self.x, self.y], (1, 3))
        self.assertEqual(run['AA'], run['BB'])
        self.assertEqual(run['AA']['points'], run['AB']['points'])
        self.assertEqual(run['BB']['points'], run['BA']['points'])

    def test_shared_set_ignores_order(self):
        g = dict(AA=dict(ids=[1, 2, 3, 4]), BB=dict(ids=[1, 3, 2, 5]))
        self.assertEqual(overlap(g, 2), Fraction(1, 2))
        self.assertEqual(overlap(g, 3), 1)
        self.assertEqual(overlap(g, 4), Fraction(3, 4))

    def test_average_within_shuffle_before_comparison(self):
        # Opposite individual rankings can exactly cancel in a given shuffle.
        values = dict(AA=[1, 2, 4], AB=[3, 1, 5], BB=[4, 5, 4], BA=[2, 4, 6])
        stats = comparisons({k: [Fraction(x, 10) for x in v] for k, v in values.items()})
        self.assertEqual(stats['A']['wins'], 2)
        self.assertEqual(stats['B']['wins'], 1)
        self.assertEqual(stats['Both'], dict(own=float(Fraction(1, 3)), borrowed=.35,
                                             wins=1, ties=1, losses=1))
