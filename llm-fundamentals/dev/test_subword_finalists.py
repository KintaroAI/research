"""F383. Verify fixed budgets, exact replay of the earlier fit and split alignment."""
import unittest

import numpy as np

import finalist_policy as policy
from test_subword_accept import Acceptance,Width,Long,StoryBank,Prekeys

eq = np.testing.assert_array_equal


class Finalists(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3834)

    def test_unpriced_irrelevance(self):
        x = self.rng.random((64,4,96))
        ref = self.rng.random((64,64))
        for k in (1,2):
            old = policy.signals(x[:,:k],ref)
            damaged = x.copy()
            damaged[:,k:] = np.nan
            for a,b in zip(old,policy.signals(damaged[:,:k],ref[:]),strict=True):
                eq(a,b)

    def test_tie_and_last_slice(self):
        x = np.ones((2,4,96))
        ref = np.ones((2,64))
        x[:,0,64:] = .25
        x[:,1,64:] = .25
        x[:,2,64:] = 0.
        a,b = policy.signals(x[:,:1],ref)
        eq(a,np.zeros(2))
        eq(b,np.full((2,2),24.))
        c,d = policy.signals(x[:,:2],ref)
        eq(c,a)
        eq(d[:,1],np.zeros(2))
        e,f = policy.signals(x,ref)
        eq(e,[2,2])
        eq(f[:,1],[8.,8.])

    def test_logical_positions(self):
        self.assertEqual(policy.logical(2,64,0)['logical'],64*(762+158+127))
        self.assertEqual(policy.logical(1,32,32)['logical'],32*(381+158+191))
        x = policy.logical(4,64,48)
        self.assertEqual(x['physical']-x['logical'],(191+127)*16)
        with self.assertRaises(AssertionError):
            policy.logical(3,64,32)

    def test_agree_with_prior(self):
        size = 3072
        x = self.rng.random((size,4,96))
        ref = self.rng.random((size,64))
        a,b = self.rng.normal(size=(2,size,4))
        rank,z = policy.old.features(x,ref,a,b)
        selected,fields = policy.signals(x,ref)
        eq(rank,selected)
        eq(fields,z[:,:2])
        row = np.arange(size)
        partition = dict(fit=row[:2048],calibrate=row[2048:2560])
        truth = (z[:,0]>0)&(z[:,1]>1.)
        model = policy.old.learn(z,truth,partition)
        expected = policy.old.decide(z,model,{})
        for k,old in [('Four','Price2'),('Gain4','Gain'),('Joint4','Joint4'),('Initial4','Initial4')]:
            values = policy.matrix(k,dict(Four=fields),z)
            rule = policy.fit_rule(k,values,truth,partition['fit'],partition['calibrate'])
            self.assertEqual(model[old],rule)
            score,use = policy.apply(k,values,rule)
            eq(score,expected[old])
            eq(use,expected['accepted-'+old])

    def test_train_test_separation(self):
        n = 1536
        plan = dict(bank=np.array([np.arange(768),np.arange(768,1536)]),
                    query=np.tile(np.arange(n),(2,1)))
        original = policy.old.split(plan)
        sets = set()
        for seed in policy.SEEDS:
            train,cal = policy.split(plan,seed)
            self.assertTrue(set(train%n).isdisjoint(cal%n))
            self.assertEqual(len(set(train%n)),1024)
            if seed==3801:
                eq(train,original['fit'])
                eq(cal,original['calibrate'])
            sets.add(frozenset(cal))
        self.assertEqual(len(sets),25)

    def test_gate(self):
        self.assertEqual(policy.boundaries(),9)
        self.assertFalse(policy.permitted(.01,0.,0.,1,10))
        self.assertTrue(policy.permitted(.01,.001,0.,60,100))

    def test_no_similarity_leak(self):
        inputs = {k:self.rng.random((24,2)) for k in policy.READ}
        extra = self.rng.random((24,8))
        for k in [*policy.READ,'Gain1','Gain2','Gain4']:
            eq(policy.matrix(k,inputs,extra),policy.matrix(k,inputs,None))
        for k in ('Initial4','Joint4'):
            eq(policy.matrix(k,inputs,extra)[:,:2],inputs['Four'])


if __name__=='__main__':
    unittest.main()
