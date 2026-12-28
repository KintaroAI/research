"""C89 boundary, budget, causality, tamper and synthetic replay tests."""
from copy import deepcopy
from random import Random
import unittest

import margin_stop as p
import check_margin_stop as audit
from test_relative_messages import synthetic


class MarginTests(unittest.TestCase):
    def test_both_leads_and_complete_observations(self):
        q = p.c85.TransitionNode([0,1,2,3],[0]*24)
        d = q.bank.cells[q.bank.lead]
        q.counts[:3] = [11,10,6]
        d.seen,d.cover,d.table,d.costs = 32,15,[0,1,1,0],[6,14,9,2,14]
        self.assertTrue(p.assess(q)['ready'])
        for field,value in [('seen',31),('cover',7),('table',[0,1,None,0]),('costs',[5,14,9,2,14])]:
            prev = getattr(d,field)
            setattr(d,field,value)
            self.assertFalse(p.assess(q)['ready'])
            setattr(d,field,prev)
        q.counts[2] = 7
        self.assertFalse(p.assess(q)['ready'])
        q.counts[:3] = [1,12,9]
        self.assertFalse(p.assess(q)['ready'])

    def test_equal_endpoint_errors_cancel(self):
        q = p.c85.TransitionNode([0,1,2,3],[0]*24)
        q.counts[:3] = [15,15,0]
        d = q.bank.cells[q.bank.lead]
        for _ in range(5):
            for i in range(4):
                for j in range(4):
                    d.teach(i,j,[0,1,1,0][i]^[0,1,1,0][j])
        before = p.assess(q)
        for i in range(20):
            d.teach(i%4,i%4,1)
        after = p.assess(q)
        self.assertEqual(after['costs'][0],20)
        self.assertTrue(after['ready'])
        self.assertEqual(before['gap'],after['gap'])

    def test_no_fixed_points(self):
        for seed in range(20,60):
            order = p.permute(seed)
            self.assertEqual(order,audit.permutation(str(seed)))
            self.assertEqual(sorted(order),list(p.N))
            self.assertTrue(all(v!=i for i,v in enumerate(order)))

    def test_early_cutoff_and_no_later_deliveries(self):
        spec,rows = synthetic()
        stream = p.c81.live([(x,e,None,z) for x,e,y,z in rows[:1024]],False)
        r,_ = p.train(spec['initial'],spec['top'],spec['mapping'],stream,[128]*8)
        self.assertTrue(all(len(h['trace'])==128 for h in r['logs']))
        self.assertEqual(r['accepted'][128:],['.'*8]*896)
        self.assertEqual(r['costs']['broadcasts'],2048)
        self.assertEqual(r['costs']['sorts'],0)
        self.assertEqual(r['costs']['created'],48)
        self.assertEqual(r['costs']['readiness'],0)
        self.assertEqual(p.c85.Resident.live,0)
        f = p.evaluate(r,spec,rows[:1024],rows[1024:],'Yoked')
        self.assertEqual(f['costs']['frozen'],7168)
        self.assertTrue(all(q['bad'] for q in f['cells']))

    def test_rebuild_noisy_and_clean_without_lower_feedback(self):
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
                    practice[i] = (x,practice[i][1],y,p.old.relations(y,2))
            data = {}
            for arm in p.ARMS:
                stream = p.c81.live([(x,h,None,z) for x,h,y,z in practice],False)
                args = spec['initial'],spec['top'],spec['mapping'],stream
                times = [None]*8
                if arm=='Never':
                    rec,_ = p.c87.train(*args,'Agree')
                elif arm=='Margin':
                    rec,_ = p.train(*args)
                else:
                    times = [data['Margin']['stops'][j] for j in p.permute(17)]
                    rec,_ = p.train(*args,times)
                data[arm] = rec
                result = p.evaluate(rec,spec,practice,rows[1024:],arm)
                def check(r):
                    return audit.inspect(arm,r,data['Never'],practice,rows[1024:],spec['top'],spec['mapping'],
                                        spec['initial'],spec['layout'],spec['signs'],spec['components'],times)
                self.assertEqual(result,check(rec))
                if arm=='Margin':
                    bad = deepcopy(rec)
                    bad['logs'][0]['blocks'][0]['test']['lead'] += 1
                    with self.assertRaises(AssertionError):
                        check(bad)
                    if k==1:
                        self.assertGreater(result['costs']['frozen'],0)
                        self.assertEqual(result['frozen']['test'],0)
                if arm=='Yoked':
                    self.assertEqual(data['Margin']['costs']['lower'],rec['costs']['lower'])
                    bad = deepcopy(rec)
                    bad['sent'][-1] = ''.join('1' if v=='0' else '0' for v in rec['sent'][-1])
                    with self.assertRaises(AssertionError):
                        check(bad)

    def test_fresh_and_replay_gates(self):
        def outcome(arm):
            cells = [dict(bad=arm=='Yoked' and j==0,stop=768 if j<8 and arm!='Never' else None,
                     blocks=[dict(exact=arm!='Yoked' or j!=0)]) for j in p.N]
            return dict(cells=cells,costs=dict(frozen=sum(1024-q['stop'] for q in cells if q['stop'])),
                blocks=[0]*8,frozen=dict(test=int(arm=='Yoked'),exact=8,paths=[True]*8,lower=0,
                swaps=dict(conflicts=1800,joint=1440,noise_flips=0)))
        layouts = {s:dict(stats={k:{a:outcome(a) for a in p.ARMS} for k in audit.COUNTS}) for s in audit.SEEDS}
        def verdict():
            out = p.judge(layouts)
            self.assertEqual(out,audit.report(layouts))
            return out['4']
        self.assertTrue(verdict()['safe'] and verdict()['timing'])
        case = layouts['8901']['stats']['4']['Margin']
        case['cells'][0]['stop'] = 896
        case['costs']['frozen'] -= 128
        self.assertFalse(verdict()['safe'])
        self.assertTrue(verdict()['groups']['replay']['safe'])
        layouts['8901']['stats']['4']['Margin'] = outcome('Margin')
        layouts['8401']['stats']['4']['Margin']['frozen']['test'] = 1
        self.assertFalse(verdict()['safe'])


if __name__=='__main__':
    unittest.main()
