"""C53 controls for shared selection and private state."""
from fractions import Fraction
from unittest import TestCase

from cue_reliability import Observation
from fresh_pairs import resamples
from practice_selection import query
from shared_questions import MARGIN, choose, contrast, select, verdict


class SharedQuestions(TestCase):
    def test_joint_choice_can_be_neither_favorite(self):
        groups = {'x': [(2, 3)], 'y': [(1, 8)], 'z': [(0, 6)]}
        available = [groups, groups.copy()]
        a = dict(x=Fraction(1, 4), y=0, z=Fraction(1, 6))
        b = dict(x=0, y=Fraction(1, 4), z=Fraction(1, 6))
        self.assertEqual(choose([a, b], available, True), ('z', 'z'))
        self.assertEqual(choose([a, b], available, False), ('x', 'y'))
        a['z'] = b['z'] = 0
        self.assertEqual(choose([a, b], available, True), ('y', 'y'))

    def test_shared_ids_keep_private_fits(self):
        d = (1, 0, 0, 0, 0)
        items = [dict(delta=d, usable=i != 1) for i in range(6)]
        calls = []
        def observer(vote):
            def reveal(i):
                calls.append((i, vote))
                return Observation(d, vote)
            return reveal
        a, b = select(items, (observer(0), observer(1)), list(range(6)), [d], 4, budget=4)
        self.assertEqual(calls, [(i, j) for i in (0, 2, 3, 4) for j in (0, 1)])
        self.assertEqual(a['ids'], b['ids'])
        p, q = [r['points']['4']['forecasts']['1,0,0,0,0'][0] for r in (a, b)]
        self.assertLess(p, q)
        self.assertEqual(p + q, 1)

    def test_continuation_and_swap_symmetry(self):
        deltas = [(1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (1, -1, 0, 0, 0)]
        items = [dict(delta=d, usable=True) for d in deltas*8]
        order = list(range(24))
        def a(i):
            return Observation(items[i]['delta'], i % 2)
        def b(i):
            return Observation(items[i]['delta'], 1)
        def run(prefix, observers=(a, b)):
            return select(items, observers, order, deltas, prefix, budget=16)
        for arm, callback in zip(run(0), (a, b), strict=True):
            self.assertEqual(arm, query(items, callback, order, deltas, 'Disagreement', (16,)))
        hybrid = run(8)
        self.assertEqual(hybrid, run(8, (b, a))[::-1])
        self.assertNotEqual(hybrid[0]['ids'][8:], hybrid[1]['ids'][8:])
        for path, shared in zip(hybrid, run(16), strict=True):
            self.assertEqual(path['ids'][:8], shared['ids'][:8])
            self.assertEqual(path['scores'][:8], shared['scores'][:8])

    def test_compensating_individual_changes(self):
        def path(a, b, n):
            return dict(A=dict(brier=a), B=dict(brier=b), distinct=n)
        rows = [dict(Hybrid=path(.125, .375, 68), Independent=path(.25, .25, 76))]*32
        result = contrast(rows, 'Hybrid', 'Independent', resamples())
        self.assertEqual(result['pairs'], [0, 32, 0])
        self.assertEqual(result['individuals'], [32, 0, 32])
        self.assertEqual(result['split'], 32)
        self.assertEqual(result['above'], 32)
        self.assertEqual(result['saved_pools'], [8, 8])
        self.assertEqual(result['verdict'], 'Preserved')

    def test_strict_margins_and_pool_agreement(self):
        self.assertEqual(verdict([0, 0], [-.001, MARGIN], MARGIN), 'Inconclusive')
        self.assertEqual(verdict([0, .001], [.0001, .0003], MARGIN), 'Inconclusive')
        self.assertEqual(verdict([.001]*2, [.0006, .002], MARGIN), 'Too costly')
        self.assertEqual(verdict([-.001]*2, [-.002, -.0001], 0), 'Better')
        self.assertEqual(verdict([.001]*2, [.0001, .002], 0), 'Worse')
