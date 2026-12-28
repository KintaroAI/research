"""Small constructed checks for C106. No experiment archives required."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
import unittest

import check_distinct_witnesses as audit
import distinct_witnesses as run
from test_rival_messages import history, toy


def small(unit, ids):
    rows, ops = history(unit, list(range(8)))
    return run.discover([rows[k] for k in ids+[ids[-1]]*(8-len(ids))], ops, 8)[0]


class Witness(unittest.TestCase):
    def test_disjoint_copies_still_fail(self):
        unit = toy((0, 0), (0, 0))
        state = small(unit, [0, 128, 160, 168])
        self.assertIsNotNone(run.select(state, 'Unique'))
        self.assertTrue(all(state['witness']))
        self.assertFalse(any(ok for w in state['witness'] for k, ok in w))
        self.assertIsNone(state['four'])
        self.assertFalse(run.prior.profile(unit)['exact'])

    def test_witness_when_three_inputs_change(self):
        unit = toy()
        state = small(unit, [0, 128, 192, 224])
        self.assertEqual(run.select(state, 'Unique'), state['four'])
        self.assertIn(state['four'], run.prior.profile(unit)['exact'])
        self.assertTrue(all(any(ok for _, ok in group) for group in state['witness']))

    def test_two_old_groupings_and_an_ambiguous_pair(self):
        state = small(toy((0, 0), (0, 0)), [0, 128, 160, 168, 170])
        self.assertIsNotNone(run.select(state, 'Both'))
        self.assertIsNone(run.select(state, 'Unique'))
        self.assertIsNone(run.select(state, 'Four'))
        self.assertGreater(state['prior']['classes']['Both'], 1)

    def test_signed_bitsets_agree_with_direct_histories(self):
        for ours, other in product([(0, 0), (1, 2)], [(0, 1), (1, 1)]):
            unit = toy(ours, other)
            order = run.prior.shuffle('test', 'Walk', 8, 3)
            samples, ops = history(unit, order)
            rows = samples[::5] + samples[:12]
            self.assertEqual(len(rows), 64)
            bits = [audit.base.mask(x) for x in zip(*(a+b for a, b in rows))]
            data = audit.ref.computations(bits[:8], bits[8:], [p['table'] for p in unit['start']['paths']])
            states = run.discover(rows, ops)
            for n, actual in zip(run.TIMES, states, strict=True):
                self.assertEqual(actual, audit.checkpoint(bits[:8], data, n))
            bad = deepcopy(states)
            bad[-1]['equal'] ^= 1
            with self.assertRaises(AssertionError):
                self.assertEqual(bad[-1], audit.checkpoint(bits[:8], data, 64))
            expected = audit.ref.profile(unit, audit.reference(unit['start'], ours),
                                          audit.reference(unit['rival'], other))
            self.assertEqual(run.prior.profile(unit), expected)

    def test_cost_and_prefix_stop(self):
        counts = [0, 0]

        def meter(j):
            def call(a, b):
                counts[j] += 1
                return a ^ b
            return call

        ops = [meter(j) for j in range(2)]
        rows, _ = history(toy(), list(range(8)))
        stream = [rows[j] for j in [0, 128, 192, 224]*16]
        checks = run.discover(stream, ops)
        self.assertEqual(counts, [64*(28+784), 64*28])
        self.assertEqual((checks[-1]['equal'] | checks[-1]['unequal']).bit_count(), 28)
        self.assertEqual((int(checks[-1]['prior']['same'], 16) |
                          int(checks[-1]['prior']['different'], 16)).bit_count(), 2184)
        partial = run.discover(stream[:8], ops, 8)
        self.assertEqual(checks[:1], partial)
        self.assertEqual(run.first(checks, 'Four'), (8, partial[0]['four']))
        # A continuation cannot revoke an earlier decision.
        changed = run.discover(stream[:8] + rows[13:69], ops)
        self.assertEqual(run.first(checks, 'Four'), run.first(changed, 'Four'))
        rejected = run.discover([rows[0]]*64, ops)
        self.assertEqual(run.first(rejected, 'Four'), (64, None))


class Timing(unittest.TestCase):
    def test_matching_exact_deadlines_and_admissions(self):
        times = range(8, 65, 8)
        cases = {}
        for i in range(32):
            t = 64 if i == 0 else 8*(1+i%3)
            actions = dict(Wait=(t, None), Unique32=(32, 10 if i < 20 else None),
                           Four32=(32, 10 if i < 7 else None))
            cases['trial', 0, i] = dict(actions=actions, four={v: 20+v for v in times})
        budget = run.budgets(cases)
        allocations = Counter()
        for key, rec in cases.items():
            rows = list(run.matched(key, rec, budget))
            for name, t, code, weight in rows:
                allocations[name, 'weight'] += weight
                allocations[name, 'time'] += weight*t
                allocations[name, 'kept'] += weight*(code is not None)
                if name == 'Clock' and key[2] == 0:
                    self.assertNotEqual(t, 64)
                if name != 'Blind':
                    self.assertEqual(code, 20+t)
            prob, = [w for name, _, _, w in rows[:1] if name == 'Blind']
            self.assertEqual(prob, Fraction(7, 20))
        for name in ('Clock', 'Pace', 'Blind'):
            self.assertEqual(allocations[name, 'weight'], 32)
        self.assertEqual(allocations['Blind', 'kept'], 7)
        for name in ('Clock', 'Pace'):
            self.assertEqual(allocations[name, 'time'], sum(x['actions']['Wait'][0] for x in cases.values()))

    def test_boundaries_and_one_sided_guard(self):
        methods = {k: Counter(held=400, live=200, correct=9, wrong=0, scenes=512) for k in run.METHODS}
        methods['First']['wrong'] = methods['Unique32']['wrong'] = 1
        methods['Blind']['correct'] = Fraction(89, 10)
        methods['Pace']['held'] = methods['Clock']['held'] = 404
        methods['Both32']['held'] = 399
        yes = run.decision(methods, 400, 400, 10, 10, 0)
        self.assertTrue(yes['passed'] and yes['safe'])
        self.assertFalse(yes['gain'])
        methods['Both32']['held'] -= 1
        methods['Wait']['scenes'] += 1
        bad = run.decision(methods, 400, 400, 10, 10, 1)
        self.assertFalse(bad['passed'] or bad['safe'])
        self.assertFalse(bad['timed']['preserve'] or bad['timed']['savings'] or bad['fixed']['both'])


class Teaching(unittest.TestCase):
    def test_unused_table_and_active_scores(self):
        p = run.prior.profile(toy())
        base, extra = p['base'], p['keys'][0]
        empty = run.evaluate((base, '-', False))
        muted = run.evaluate((base, extra, True))
        active = run.evaluate((base, p['cross'], False))
        self.assertEqual(empty[2], muted[2])
        self.assertNotEqual(empty[2], active[2])
        for row in (empty, active):
            audit.ref.verify_tasks(row[:3])
        broken = deepcopy(muted[2])
        broken[0]['live'] += 1
        with self.assertRaises(AssertionError):
            audit.ref.verify_tasks((base, '-', broken))


if __name__ == '__main__':
    unittest.main()
