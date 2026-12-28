"""C111 uses development layout 16, separate from known and registered fresh layouts."""
from copy import deepcopy
from itertools import permutations
import unittest

import numpy as np

import check_request_input as audit
import request_input as c


class Local(unittest.TestCase):
    def test_trigger_timing(self):
        def states(t):
            for i in range(5):
                if i>t:
                    raise RuntimeError('read a future state')
                yield [2,2,int(i>=t),1]
        for at in range(6):
            self.assertEqual(c.trigger(states(at)),at)

    def test_reconstruct_only_paid(self):
        old = [[3,8,1,0,0],[1,0,0,0,1],[0,1,1,1,1]]
        rows,labels = c.paid_rows('0'*32,old)
        self.assertEqual(rows,list(range(32))+[35,33,32])
        self.assertEqual(labels.tolist(),[0]*32+[1,0,1])
        with self.assertRaises(AssertionError):
            c.paid_rows('0'*32,old+old[:1])
        raw = np.arange(64)[:,None]
        got,unused = c.raw_access(raw,rows,True)
        fresh,other = c.raw_access(raw,rows,False)
        self.assertIsNone(fresh)
        self.assertEqual(got.ravel().tolist(),rows)
        self.assertEqual([int(x[0]) for _,x in unused],sorted(set(range(64))-set(rows)))
        self.assertEqual([j for j,_ in unused],[j for j,_ in other])

    def test_last_switch(self):
        rows = list(range(36))
        x = np.zeros((64,8),dtype=np.uint8)
        raw,offers = c.raw_access(x,rows,True)
        self.assertEqual(offers,[])
        def fail(*_):
            raise AssertionError('unexpected label')
        for replay in (True,False):
            result = c.restart(np.arange(3584),raw if replay else None,
                               np.ones(36,dtype=np.uint8) if replay else None,[],[],fail)
            self.assertEqual(len(result['actions']),0)
            self.assertEqual(result['states'][0][3],1792 if replay else 3584)
            self.assertEqual(result['states'][0][2],0)

    def test_costs(self):
        for method in c.ARMS:
            for when in range(6):
                z = c.cost(method,when)
                self.assertEqual(z,audit.cost(method,when))
                self.assertEqual(z['labels'],32 if method.endswith('32') else 36)
                if method in ('Stay','Stay32','Majority','Majority32'):
                    self.assertEqual(z['raw_bits'],0)
                if method=='Fresh':
                    self.assertEqual(z['stored']+z['replay'],0)
        for when in range(6):
            self.assertEqual(c.cost('Request',when),c.cost('Blind',when))

    def test_fallback(self):
        self.assertEqual(c.default(np.array([1,1,1]),[7,7,1,1]),[-2,-2,0,1])
        self.assertEqual(c.default(np.array([0,1,0,1]),[7,7,1,1]),[-1,-1,2,1])
        self.assertEqual(c.default(np.array([0,0]),[1,2,0,2]),[1,2,0,2])

    def test_exact_blind_expectation(self):
        losses = [[4,3,2],[5,6,7],[8,9,0]]
        timing = [0,0,2]
        actual = sum(sum(v[t] for v,t in zip(losses,p,strict=True)) for p in permutations(timing))
        expected = sum(sum(v[t] for t in timing) for v in losses)
        self.assertEqual(actual,2*expected)


class Development(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed,cls.layout,cls.log,_ = c.run(('16',None))

    def test_restore(self):
        self.assertEqual(audit.check_layout((self.seed,self.layout,self.log,None)),self.seed)
        self.assertEqual(self.layout['before'],self.layout['after'])

    def test_c110_archive_shape(self):
        _,model,evidence = c.detectors(self.seed)
        old = evidence['stream']
        k,layout,records,_ = c.c109.run_layout((self.seed,model,old))
        _,previous,history,_ = c.c110.run_layout((k,layout,records,model,old))
        self.assertIsInstance(history,list)
        ref = (previous,history)
        k,observed,log,_ = c.run((k,ref))
        self.assertEqual(observed,self.layout)
        self.assertEqual(audit.check_layout((k,observed,log,ref)),self.seed)

    def test_known_costs(self):
        self.assertEqual(self.layout['schedule'],{'5':76,'3':4,'0':16})
        for case in self.layout['cases']:
            for trial in case['trials']:
                trigger = trial['switch']
                outcomes = trial['results']
                if trigger==5:
                    self.assertEqual(outcomes['Stay'],outcomes['Request'])
                    self.assertNotIn('fresh',trial)
                else:
                    self.assertFalse(trial['possible'])
                    self.assertEqual(len(trial['fresh']['actions']),4-trigger)
                if trigger==0:
                    self.assertEqual(outcomes['Request'][:6],outcomes['Always'][:6])
                self.assertEqual(set(trial['bought']),{'0','3'})

    def test_closed_history(self):
        case = self.layout['cases'][0]
        for trial in case['trials']:
            for moment,current in trial['bought'].items():
                actions = trial['Search']['actions'][:int(moment)]+current['actions']
                self.assertEqual(len({a[0] for a in actions}),4)
                self.assertEqual(current['result'][6],trial['Search']['live']+c.errors(actions))
                self.assertTrue(all(x[2]==0 for x in current['states']))

    def test_tamper(self):
        old = self.log['stream']
        for part in ['replay','prefix','offer','correct','switch','score','initial']:
            case,record = deepcopy(self.layout['cases'][0]),deepcopy(self.log['cases'][0])
            trial = case['trials'][0]
            if part=='replay':trial['bought']['3']['actions'][0][2]+=1
            if part=='prefix':record['prefix']['Search']['loss']='tampered'
            if part=='offer':record['rankings'][3][5]=42
            if part=='correct':trial['Search']['actions'][0][4]^=1
            if part=='switch':trial['switch']+=1
            if part=='score':trial['results']['Majority'][4]+=1
            if part=='initial':trial['bought']['0']['before'][3]+=1
            with self.assertRaises(AssertionError):
                audit.check_case(self.seed,self.layout,[p[0] for p in self.layout['pairs']],case,record,set(old),None)


if __name__=='__main__':
    unittest.main()
