"""C92 boundary, causal order, counterexample and independent reconstruction tests."""
from copy import deepcopy
from random import Random
import unittest

import ranked_stop as p
import check_ranked_stop as audit
from test_relative_messages import synthetic


class RankedTests(unittest.TestCase):
    def test_alternative_uses_only_paid_evidence(self):
        q = p.c85.TransitionNode([0,1,2,3],[0]*24)
        lead = q.bank.lead
        k = p.base.INDEX[(2,3)]
        self.assertNotEqual(k,lead)
        q.counts[:4] = [4,1,8,8]
        self.assertFalse(p.candidate(q)['ready'])
        d = q.bank.cells[k]
        truth = [0,0,0,1]
        for _ in range(2):
            for a in range(4):
                for b in range(4):
                    d.teach(a,b,truth[a]^truth[b])
        before = q.bank.digest()
        check = p.candidate(q)
        self.assertTrue(check['ready'])
        self.assertEqual(check['state'][:2],[k,'0001'])
        self.assertEqual(q.bank.lead,lead)
        self.assertEqual(q.bank.digest(),before)
        q.counts[0] = 5
        self.assertFalse(p.candidate(q)['ready'])
        q.counts[4] = 15
        self.assertFalse(p.candidate(q)['present'])
        self.assertEqual(q.bank.digest(),before)

    def test_same_thresholds_as_leader(self):
        q = p.c85.TransitionNode([0,1,2,3],[0]*24)
        q.counts[:3] = [10,9,5]
        d = q.bank.cells[q.bank.lead]
        d.seen,d.cover,d.table,d.costs = 32,15,[0,1,1,0],[6,11,8,2,14]
        self.assertTrue(p.candidate(q)['ready'])
        for field,value in [('seen',31),('cover',7),('table',[0,1,None,0]),('costs',[5,14,9,2,14])]:
            prev = getattr(d,field)
            setattr(d,field,value)
            self.assertFalse(p.candidate(q)['ready'])
            self.assertEqual(p.candidate(q)['ready'],p.c89.assess(q)['ready'])
            setattr(d,field,prev)

    def test_harm_and_recovery_are_distinct(self):
        def example(a,b,c):
            first = dict(pair=[1,2],exact=a)
            later = dict(pair=[2,3],exact=b)
            chosen = dict(pair=[4,5],exact=c)
            stats = {'Margin':dict(cells=[dict(blocks=[first,later],stop=256)]*8),
                     'Ranked':dict(cells=[dict(blocks=[chosen],stop=128)]*8)}
            original = dict(trace=[0]*256,blocks=[dict(state=[1],digest='hash')]*2)
            changed = dict(trace=[0]*128,blocks=[dict(original=[1],digest='hash',revision=None,
                candidate=dict(present=True,state=[2]))])
            def record(o,t):
                return dict(logs=[o]*8,stops=[t]*8,broadcast=[],rounds=[],reports=[],swaps=dict(normal=[]))
            records = {'Margin':record(original,256),'Ranked':record(changed,128)}
            return p.compare(records,stats,[])['events'][0]
        self.assertEqual(example(False,True,True),dict(override=True,immediate=1,lasting=0,saved=128))
        self.assertEqual(example(True,True,False),dict(override=True,immediate=-1,lasting=-1,saved=128))
        self.assertEqual(example(False,True,False),dict(override=True,immediate=0,lasting=-1,saved=128))
        self.assertEqual(example(False,False,True),dict(override=True,immediate=1,lasting=1,saved=128))

    def test_no_lower_feedback_independent_prefix_and_scores(self):
        spec,rows = synthetic()
        for k in (1,4):
            practice = deepcopy(rows[:1024])
            if k==4:
                rng = Random(37)
                for i in range(1,1024):
                    x = practice[i-1][0].copy()
                    for idx in rng.sample(range(24),k):
                        x[idx] ^= 1
                    y = [x[j]^x[(j+1)%8]^spec['signs'][j] for j in p.N]
                    practice[i] = (x,practice[i][1],y,p.c89.old.relations(y,2))
            records,stats = {},{}
            for arm in p.ARMS:
                stream = p.c81.live([(x,h,None,z) for x,h,y,z in practice],False)
                args = spec['initial'],spec['top'],spec['mapping'],stream
                rec,_ = p.c89.train(*args) if arm=='Margin' else p.train(*args)
                records[arm] = rec
                stats[arm] = p.score(arm,rec,spec,practice,rows[1024:])
                def check(r):
                    return audit.inspect(arm,r,practice,rows[1024:],spec['top'],spec['mapping'],
                                         spec['initial'],spec['layout'],spec['signs'],spec['components'])
                self.assertEqual(stats[arm],check(rec))
                if arm=='Ranked':
                    bad = deepcopy(rec)
                    bad['logs'][0]['blocks'][0]['candidate']['lead'] += 1
                    with self.assertRaises(AssertionError):
                        check(bad)
                    bad = deepcopy(rec)
                    bad['sent'][-1] = ''.join(str(1-int(v)) for v in bad['sent'][-1])
                    with self.assertRaises(AssertionError):
                        check(bad)
            impact = p.compare(records,stats,rows[1024:])
            self.assertEqual(impact,audit.impact(records,stats,rows[1024:]))
            self.assertLessEqual(stats['Ranked']['costs']['lower'],stats['Margin']['costs']['lower'])
            if k==1:
                self.assertEqual(stats['Ranked']['frozen']['test'],0)

    def test_both_groups_must_gain(self):
        def case(win):
            def outcome(m):
                cells = [dict(stop=256,blocks=[dict(exact=True)],bad=False)]*8
                return dict(cells=cells,costs=dict(active=2048),blocks=[0]*8,
                  frozen=dict(test=m,exact=8-m,paths=[True]*8,lower=0,
                              swaps=dict(conflicts=2048,joint=2048,noise_flips=0)))
            return dict(Margin=outcome(win),Ranked=outcome(0),
                impact=dict(events=[dict(immediate=win,lasting=win,saved=0)],
                            live=dict(fixed=0,lost=0),frozen=dict(fixed=win,lost=0)))
        layouts = {s:dict(stats={k:case(1) for k in audit.COUNTS}) for s in audit.SEEDS}
        def verdict():
            out = p.judge(layouts)
            self.assertEqual(out,audit.report(layouts))
            return out['4']
        self.assertTrue(verdict()['benefit'])
        for s in audit.SEEDS[-4:]:
            layouts[s]['stats']['4'] = case(0)
        self.assertFalse(verdict()['benefit'])
        self.assertTrue(verdict()['safe'])
        layouts['9204']['stats']['4']['impact']['events'][0]['immediate'] = -1
        self.assertFalse(verdict()['safe'])


if __name__=='__main__':
    unittest.main()
