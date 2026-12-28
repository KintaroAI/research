"""C85. Verify arbitrary tables, delayed entrants, timing, budgets and tamper detection."""
from copy import deepcopy
from itertools import product
import unittest

import transition_votes as p
import check_transition_votes as audit
from test_relative_messages import synthetic


class TransitionTests(unittest.TestCase):
    def test_every_essential_binary_function(self):
        self.assertEqual(len(p.RULES),5)
        for truth in audit.FUNCTIONS:
            for origin in range(4):
                d = p.Differences(origin)
                self.assertFalse(d.supported())
                for a,b in product(range(4),repeat=2):
                    d.teach(a,b,truth[a]^truth[b])
                self.assertEqual(d.table,[v^truth[origin] for v in truth])
                self.assertTrue(d.supported())
                self.assertEqual(min(d.costs),0)

    def test_ambiguous_and_inconsistent(self):
        d = p.Differences(1)
        for i in range(4):
            d.teach(i,i,0)
        self.assertFalse(d.supported())
        self.assertEqual(d.entries(),'.0..')
        for i in range(3):
            d.teach(i,i,1)
        self.assertTrue(d.retired)
        self.assertEqual(min(d.costs),3)
        self.assertEqual(d.balance,-16)

    def test_late_pair_uses_first_pattern(self):
        x = [0]*24
        x[20] = 1
        q = p.TransitionNode([1,2,3,4],x)
        q.predict([0]*24)
        q.observe([0]*24,1)
        q.bank.reopen([1,2,20,21])
        k = p.base.INDEX[(20,21)]
        self.assertEqual(q.bank.cells[k].entries(),'..0.')
        q.bank.cells[k].teach(0,1,1)
        q.bank.reopen([1,2,3,4])
        q.bank.reopen([1,2,20,21])
        self.assertEqual(q.bank.cells[k].seen,0)
        self.assertEqual(q.bank.cells[k].entries(),'..0.')

    def test_transient_error_vs_drift(self):
        d = p.Differences(0)
        integrated = 0
        errors = 0
        for t in range(40):
            prior,now = max(0,t-1)%4,t%4
            truth = [0,1,1,0]
            change = truth[prior]^truth[now]^(t==1)
            integrated ^= change
            errors += integrated!=truth[now]
            d.teach(prior,now,change)
        self.assertEqual((errors,d.entries(),min(d.costs)),(39,'0110',1))

    def test_control_timing_and_independent_check(self):
        spec,rows = synthetic()
        args = spec['initial'],spec['top'],spec['mapping']
        old,_ = p.c84.train(*args,p.c81.live(rows[:1024],False))
        for arm in p.ARMS:
            stream = p.c81.live([(x,h,None,z) for x,h,y,z in rows[:1024]],False)
            rec,_ = p.train(*args,stream,arm=='Transitions')
            if arm=='Integrated':
                self.assertEqual(rec['logs'],old['logs'])
                self.assertNotEqual(rec['sent'],old['sent'])
            result = p.evaluate(rec,spec,rows[:1024],rows[1024:],arm)
            def verify(record):
                return audit.inspect(arm,record,rows[:1024],rows[1024:],spec['top'],spec['mapping'],
                                     spec['initial'],spec['layout'],spec['signs'],spec['components'])
            self.assertEqual(result,verify(rec))
            self.assertEqual(result['frozen']['test'],0)
            self.assertEqual(sum(d['toggles'] for d in result['cells']),0)
            altered = deepcopy(rec)
            altered['sent'][1] = '00000000'
            with self.assertRaises(AssertionError):
                verify(altered)
            altered = deepcopy(rec)
            altered['logs'][0]['blocks'][0]['digest'] = 'bad'
            with self.assertRaises(AssertionError):
                verify(altered)

    def test_gate_limits(self):
        def cell(misses):
            return dict(blocks=[0]*6+[0,misses],frozen=dict(exact=7,paths=[True]*6+[False]*2,
                lower=409,test=misses,swaps=dict(conflicts=1800,joint=1440,noise_flips=409)))
        def score(d):
            result = p.judge(d)
            self.assertEqual(result,audit.report(d))
            return result
        d = {str(i):dict(stats={k:dict(Integrated=cell(410),Transitions=cell(409))
                                for k in audit.COUNTS}) for i in range(4)}
        for q in score(d).values():
            self.assertTrue(q['practical'] and q['frozen'])
            self.assertFalse(q['checks']['0']['Integrated']['useful'])
            self.assertTrue(q['checks']['0']['Transitions']['useful'])
        d['2']['stats']['2']['Transitions'] = cell(411)
        self.assertFalse(score(d)['2']['practical'])
        self.assertFalse(score(d)['2']['frozen'])


if __name__=='__main__':
    unittest.main()
