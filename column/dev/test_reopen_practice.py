"""C98. Synthetic signed cycles, simultaneous faults, restart and independent replay."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

import reopen_practice as p
import check_reopen_practice as audit
from test_reader_feedback import fixture


def synthetic():
    states,item,_,_ = fixture()
    gauge=[1,0]*4
    signs=[1,1,0,0,1,0,0,1]
    start=[[states[j][0],'0110',gauge[j]^signs[j]] for j in p.N]
    def setup(js):
        pairs,s = p.targets(list(range(24)),signs.copy(),js,[9,11],[0,1],[0,0 if 4 in js else 1])
        return dict(changed=js,pairs=pairs,signs=s,affected=sorted(set(js)|{(j-2)%8 for j in js}))
    spec = dict(switch=2,top=states[8:],start=start,mapping=item['mapping'],gauge=gauge,
                cases=dict(Stable=setup([]),Single=setup([0]),Across=setup([0,3]),Opposite=setup([0,4])))
    rng=Random(271)
    rows=[]
    x=[0]*24
    for i in range(1792):
        if 1<i<1280:
            x=x.copy()
            for j in rng.sample(range(24),4):
                x[j]^=1
        if i>=1280:
            x=[rng.randrange(2) for _ in range(24)]
        rows.append((x,[rng.randrange(2) for _ in range(16)]))
    return spec,rows


def exercise(spec,rows,arm,case):
    q = spec['cases'][case]
    data = list(p.episode(rows,spec,q))
    stream = p.c81.live([(x,h,None,z) for x,h,y,z in data],False)
    rec,_ = p.train(arm,spec['start'],spec['top'],spec['mapping'],stream)
    scored = p.score(rec,spec,q,data[:1280],data[1280:])
    if arm=='Relay':
        rec['carry']=[]
        scored['carry']=p.probes(p.carry(spec['start'],rec['end']),spec,q,data[1280:],rec['carry'])
    return rec,scored


class Practice(unittest.TestCase):
    def test_every_fault_pattern_and_learned_order(self):
        spec,_=synthetic()
        for order in [list(range(8)),[3,2,7,4,1,5,6,0]]:
            wires = p.wiring([spec['top'][i] for i in order],spec['mapping'])
            for bad in product((0,1),repeat=8):
                fail=[bad[i]^bad[(i+2)%8] for i in order]
                for j,w in enumerate(wires):
                    n=sum(bad[j%2::2])
                    alarm=p.alarm('Relay',w,fail)
                    self.assertEqual(alarm,bool((n==1 and bad[j]) or (n==3 and not bad[j])))
                    self.assertFalse(p.alarm('Frozen',w,fail))
                    if n==2 and bad[j] and bad[j-4]:
                        self.assertTrue(p.alarm('Readers',w,fail))

    def test_anchor_and_no_backdated_check(self):
        cell=p.Cell([p.base.INDEX[(3,5)],'1001',1])
        starts=cell.open([0]*24,0)
        self.assertEqual(starts,[0,1,3,5])
        self.assertEqual(cell.sign,1)
        self.assertTrue(all(c.seen==0 for c in cell.node.bank.cells.values()))
        log=[dict(trace=[],blocks=[])]
        x=[1]*24
        cell.predict(x,log)
        cell.update(x,1,0,log[0])
        self.assertEqual(len(log[0]['trace']),1)
        self.assertTrue(all(c.seen==0 for c in cell.node.bank.cells.values()))
        self.assertEqual(cell.node.previous,x)

    def test_common_sign_is_equivalent(self):
        spec,rows=synthetic()
        states=deepcopy(spec['start'])
        for j in range(0,8,2):
            states[j][2]^=1
        q=spec['cases']['Stable']
        h=p.probes(states,spec,q,list(p.episode(rows,spec,q))[1280:],[])
        self.assertEqual(h['status'],[1,0]*4)
        self.assertEqual((h['exact'],h['paths'],h['adjusted'],h['collateral']),(8,8,0,0))
        self.assertEqual(sum(h['lower']),2048)
        states[0][2]^=1
        h=p.probes(states,spec,q,list(p.episode(rows,spec,q))[1280:],[])
        self.assertEqual((h['exact'],h['paths'],h['adjusted'],h['collateral']),(7,6,512,1024))

    def test_starts_changing_sign_and_hidden_feedback(self):
        spec,rows=synthetic()
        original=deepcopy(spec)
        metrics={}
        for case in p.CASES:
            batch=list(audit.data(rows,spec,case))
            metrics[case]={}
            for arm in p.ARMS:
                rec,m=exercise(spec,rows,arm,case)
                metrics[case][arm]=m
                self.assertEqual(m,audit.verify_case(arm,rec,spec,spec['cases'][case],batch))
                if case=='Stable' or arm=='Frozen':
                    self.assertEqual(rec['end'],spec['start'])
                    self.assertEqual(m['costs']['active'],0)
                if case=='Single' and arm=='Relay':
                    self.assertEqual(rec['logs'][0][0]['wake'],2)
                    self.assertEqual(m['test']['test'],0)
                    self.assertEqual(m['carry']['test'],1024)
                    for key in ['anchor','wake']:
                        tamper=deepcopy(rec)
                        tamper['logs'][0][0][key]+=1
                        with self.assertRaises(AssertionError):
                            audit.verify_case(arm,tamper,spec,spec['cases'][case],batch)
                    rec['logs'][0][0]['trace'][0][0][0].reverse()
                    with self.assertRaises(AssertionError):
                        audit.verify_case(arm,rec,spec,spec['cases'][case],batch)
                if case=='Opposite' and arm=='Readers':
                    self.assertTrue(all(rec['logs'][j][0]['wake']==2 for j in range(0,8,2)))
                if case=='Opposite' and arm=='Relay':
                    self.assertFalse(any(rec['logs'][j] for j in [2,6]))
                    self.assertTrue(all(rec['logs'][j][0]['wake']>2 for j in [0,4]))
        self.assertEqual(original,spec)
        layouts={s:dict(spec,metrics=metrics) for s in audit.SEEDS}
        self.assertEqual(p.judge(layouts),audit.decide(layouts))


if __name__=='__main__':
    unittest.main()
