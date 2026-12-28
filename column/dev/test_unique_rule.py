"""Synthetic checks only, including ambiguous rules and synchronized release."""
from copy import deepcopy
import unittest

import unique_rule as run
import check_unique_rule as audit
from test_ready_pairs import example
from unique_rule import c86, c90, c93


def synthetic(rows, spec, name='Unique', deadlines=None):
    return run.train(c90.practice(rows[:1024], spec), c86.lotteries('toy'), name, deadlines)


class Stop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.raw, cls.rows, cls.truth = example()
        cls.hits, cls.timing = audit.c93.events(cls.raw, cls.truth)
        cls.ref = c90.reference(cls.spec)

    def test_one_zero(self):
        s = c86.Sender(0)
        self.assertFalse(run.locked(s, 1, None))
        s.misses = [1, 0, 2, 1, 0]
        self.assertFalse(run.locked(s, 6, None))
        self.assertTrue(run.locked(s, 6, 6))
        s.misses[-1] = 1
        self.assertTrue(run.locked(s, 7, None))
        self.assertFalse(run.locked(s, 7, 8))
        s.misses[1] = 1
        self.assertFalse(run.locked(s, 8, None))
        self.assertTrue(run.locked(s, 256, None))

    def test_fixed_reproduces_demand_and_direct(self):
        for model, name in [('Demand', 'Fixed256'), ('Direct', 'Direct')]:
            a, b, t = synthetic(self.rows, self.spec, name)
            net, rec, clock = c93.train(c90.practice(self.rows[:1024], self.spec), model, c86.lotteries('toy'))
            self.assertEqual(a, net)
            self.assertEqual(clock, t['discovery'])
            for k in ('counts', 'guesses', 'reports'):
                self.assertEqual(b[k], rec[k])
            for left, right in [('lessons','teaching'), ('signals','messages')]:
                self.assertEqual(list(map(c86.bits, zip(*b[left], strict=True))), rec[right])

    def test_onsets(self):
        net, rec, clock = synthetic(self.rows, self.spec)
        bar, post, schedule = synthetic(self.rows, self.spec, 'Barrier')
        self.assertEqual(net['rules'], bar['rules'])
        self.assertEqual(rec['signals'], post['signals'])
        self.assertTrue(all(t == max(clock['stops'])+1 for t in schedule['starts']))
        self.assertTrue(any(t < max(clock['stops'])+1 for t in clock['starts']))
        for r, (j,k) in enumerate(net['routes']):
            t = max(clock['stops'][j], clock['stops'][k])
            self.assertEqual(clock['starts'][r], t+1)
            self.assertEqual(min(x for x in clock['first'][r] if x), t+1)
            self.assertEqual(sum(abs(v) for v in net['margins'][r]), 1024-t)
        local, _, meta = synthetic(self.rows, self.spec, 'Local')
        self.assertEqual(meta['starts'], [t+1 for t in meta['discovery']['announced']])
        self.assertEqual(local['inputs'], net['inputs'])

    def test_rotation(self):
        net, _, meta = synthetic(self.rows, self.spec)
        delta = [m-meta['discovery']['cut'] for m in meta['stops']]
        comparisons = audit.assignments(net,delta)
        self.assertEqual(set(comparisons),set(run.SHIFTS))
        for i, name in enumerate(run.SHIFTS, 1):
            waits = run.rotation(net,meta,i)
            self.assertEqual(waits,comparisons[name])
            _, _, clock = synthetic(self.rows, self.spec, name, waits)
            for k in ('starts','stops'):
                self.assertCountEqual(meta[k],clock[k])
        net['senders'].pop()
        self.assertIsNone(run.rotation(net,meta,1))

    def test_shift_verification(self):
        net, _, clock = synthetic(self.rows,self.spec)
        scheduled = run.rotation(net,clock,3)
        fit = synthetic(self.rows,self.spec,'Shift3',scheduled)
        stats, _ = run.evaluate(self.spec,self.rows,self.ref,fit,'Shift3')
        audit.validate_arm('toy',self.raw,self.truth,'Shift3',self.timing,self.hits,
                           {'Shift3':scheduled},fit[1],stats,self.ref)

    def test_no_evidence(self):
        x = [(0,)*23+(i%2,) for i in range(1024)]+self.rows[1024:]
        net, rec, clock = synthetic(x, self.spec)
        self.assertTrue(clock['discovery']['timeout'])
        self.assertEqual(clock['forced'],list(range(len(net['senders']))))
        self.assertEqual([1025]*8,clock['starts'])
        self.assertFalse(any(rec['signals']))
        self.assertFalse(any(net['seen']))

    def test_probe_changes_never_influence_training(self):
        altered = self.rows[:1024]+self.rows[1024:][::-1]
        self.assertEqual(synthetic(altered,self.spec),synthetic(self.rows,self.spec))

    def test_reconstruct_and_detect_corruption(self):
        for name in run.CORE:
            fit = synthetic(self.rows,self.spec,name)
            stats, _ = run.evaluate(self.spec,self.rows,self.ref,fit,name)
            def check(state):
                audit.validate_arm('toy',self.raw,self.truth,name,self.timing,self.hits,{},state,stats,self.ref)
            check(fit[1])
            broken = deepcopy(fit[1])
            broken['guesses'][1] = '11111111'
            with self.assertRaises(AssertionError):
                check(broken)
            if name == 'Unique':
                stats['schedule']['stops'][2] += 1
                with self.assertRaises(AssertionError):
                    check(fit[1])


if __name__ == '__main__':
    unittest.main()
