"""C110 tests on small invented cases, never registered layouts."""
from copy import deepcopy
import unittest

import numpy as np

import check_request_examples as audit
import request_examples as c
from test_recombine_detectors import synthetic


def demo():
    old,stream = synthetic()
    key,base,traces,_ = c.prior.run_layout(('demo',old,stream))
    key,new,logs,cpu = c.run_layout((key,base,traces,old,stream))
    return key,new,logs,base,traces,old,stream


class Request(unittest.TestCase):
    def test_one_reply(self):
        send = c.oracle(np.arange(32)%2)
        self.assertEqual(send(4,0),1)
        self.assertEqual(send(3,0),0)
        with self.assertRaises(AssertionError):
            send(4,1)
        for j in (5,6):
            send(j,1)
        with self.assertRaises(AssertionError):
            send(7,1)

    def test_balanced_split(self):
        x = np.zeros((32,5),dtype=np.uint8)
        x[2,0] = x[3,1] = x[2,2] = x[4,2] = 1
        x[:,4] = 1
        available = np.ones(32,dtype=bool)
        losses = np.array([0,0,0,0,2])
        random,best,score,ones = c.screen(x,losses,available,np.arange(32))
        self.assertEqual((random,best,score),(0,2,2))
        available[2] = False
        random,best,score,_ = c.screen(x,losses,available,np.arange(32)[::-1])
        self.assertEqual((random,best,score),(31,4,1))
        self.assertEqual(ones[:5].tolist(),[0,0,2,1,1])

    def test_initial(self):
        votes = np.zeros((32,2),dtype=np.uint8)
        votes[:,1] = 1
        y = np.tile(np.arange(8)%2,(32,1))
        loss,log = c.initial(c.practice(votes,y),2)
        self.assertFalse(loss.flags.writeable)
        self.assertEqual(log['guesses'][7],'0'+'1'*31)
        self.assertEqual(log['reports'][6],'1'*32)
        self.assertEqual(loss[7].tolist(),[32,0])
        self.assertEqual(loss[6].tolist(),[0,32])

    def test_informative_answer(self):
        x = np.zeros((32,2),dtype=np.uint8)
        x[31,1] = 1
        y = x[:,1].copy()
        old = np.zeros(2,dtype=np.uint8)
        for mode in ('Split','Random'):
            a = c.ask(mode,old,x,c.oracle(y),np.arange(2),[np.arange(32)]*4)
            self.assertEqual(a['actions'][0],([31,1,1,0,0] if mode=='Split' else [0,1,0,0,1]))
            self.assertEqual(a['states'][3][0],int(mode=='Split'))
            self.assertEqual(a['states'][3][2],0)
            self.assertEqual(len({v[0] for v in a['actions']}),4)
        self.assertTrue((old==0).all())

    def test_unanimous_failure(self):
        offer = np.zeros((32,3),dtype=np.uint8)
        actions = c.ask('Split',np.zeros(3,dtype=np.uint8),offer,c.oracle(np.ones(32)),
                        np.arange(3),[np.arange(32)]*4)
        self.assertEqual(actions['states'][-1][2:], [4,3])
        self.assertEqual(c.guard([0,2,0,3],actions['actions'],actions['states']),[0,1,'agreement'])

    def test_guard(self):
        base = [0,1,0,2]
        actions = [[9,1,1,1,1]]*4
        states = [base]*4
        self.assertEqual(c.guard(base,actions,states),[4,4,'budget'])
        self.assertEqual(c.guard([0,1,1,2],actions,states),[0,0,'conflict'])
        self.assertEqual(c.guard([1,1,0,1],actions,states),[0,0,'unique'])
        states[2] = [1,1,0,1]
        self.assertEqual(c.guard(base,actions,states),[3,3,'unique'])


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = demo()

    def test_signed_detectors(self):
        _,new,*_ = self.data
        for case in new['cases']:
            for gate,r in enumerate(case['Search']):
                self.assertEqual(r['possible'],int(0 not in case['pair']))
                self.assertEqual(case['Scratch'][gate]['possible'],1)
                for m in ('Split','Random'):
                    for action,prior,state in zip(r[m]['actions'],[r['base']]+r[m]['states'][:-1],
                                                  r[m]['states'],strict=True):
                        if 0<action[2]<prior[3]:
                            self.assertEqual(prior[2],state[2])
                            self.assertLess(state[3],prior[3])
                        if not state[6]:
                            self.assertEqual(state[-3:],[0,0,0])

    def test_reconstruction(self):
        self.assertEqual(audit.check_layout(self.data),'demo')

    def test_detect_tampering(self):
        for what in ['guard','offer','prefix','guess','count','state','old']:
            key,new,logs,base,traces,old,stream = self.data
            changed = deepcopy(new)
            row = changed['cases'][0]['Search'][0]
            if what=='guard':
                row['guard'][0]+=1
            if what=='offer':
                changed['cases'][0]['inputs']['Search'][7]='wrong'
            if what=='prefix':
                row['base'][0]+=1
            if what=='guess':
                row['Split']['actions'][2][3] ^= 1
            if what=='count':
                row['Random']['scores'][1][14]+=1
            if what=='state':
                row['Random']['states'][3][4]+=1
            if what=='old':
                changed['after']['lower']+=1
            with self.assertRaises(AssertionError):
                audit.check_layout((key,changed,logs,base,traces,old,stream))

    def test_aggregate(self):
        _,new,*_ = self.data
        for case in new['cases']:
            for g in range(8):
                guarded = c.metrics(case,g,'Guard',4)
                split = c.metrics(case,g,'Split',4)
                uniform = c.metrics(case,g,'Random',4)
                self.assertEqual(guarded['exact'],split['exact'])
                self.assertEqual(split['screens'],uniform['screens'])
                self.assertEqual(split['bought'],4)
                self.assertLessEqual(guarded['bought'],guarded['screens'])
                self.assertGreaterEqual(guarded['live'],guarded['prefix'])


if __name__=='__main__':
    unittest.main()
