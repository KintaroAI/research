"""F380 matched complexity, causal features, acceptance and objective checks."""
import unittest

import numpy as np

import accept_policy as policy
import audit380 as audit
import subword_accept as study
from test_subword_width import Width,Long,StoryBank,Prekeys

eq = np.testing.assert_array_equal


class Acceptance(unittest.TestCase):
    def test_margin_can_be_negative(self):
        cost = np.ones((2,4,96))
        cost[:,1,32:] = 2.
        cost[:,:,0] = 100.
        cost[:,1,0] = 1.
        ref = np.ones((2,64))
        x = np.tile(np.arange(4.),(2,1))
        rank,row = policy.features(cost,ref,x,-x)
        eq(rank,[1,1])
        eq(row[0],[-64.,35.,-32.,-64.,1.,-2.,-1.,-1.])
        eq(row[0],row[1])

    def test_ties(self):
        eq(policy.cutoff(np.zeros(512)),0.)
        eq(policy.cutoff(np.arange(512.)),486.)
        with self.assertRaises(AssertionError):
            policy.cutoff(np.arange(513.))
        score = np.arange(1024.)//2
        self.assertEqual((score>policy.cutoff(score[:512])).sum(),536)
        x = np.ones((32,4,96))
        z = np.zeros((32,4))
        rank,features = policy.features(x,np.ones((32,64)),z,z)
        eq(rank,np.zeros(32))
        eq(features,np.zeros((32,8)))

    def test_formula(self):
        rng = np.random.default_rng(7314)
        c = rng.random((96,4,96))
        ref = rng.random((96,64))
        x,y = rng.normal(size=(2,96,4))
        rank,fields = policy.features(c,ref,x,y)
        choice = study.width.tree.price(c,ref,24576)
        choice.update(observed=c,reference=ref)
        info = dict(initial=x,learned=y,features=fields)
        audit.signals(choice,info)
        eq(rank,choice['rank'])
        eq(fields[:,0],choice['gain'])
        info['features'][0,7] *= -1
        with self.assertRaises(AssertionError):
            audit.signals(choice,info)

    def test_same_four(self):
        x = np.eye(128,dtype='f2')
        q = x[:32]
        row = np.stack((np.arange(32),np.arange(32)+32,np.arange(32)+64,np.arange(32)+96),axis=1)
        result = policy.similarity(x,q,row)
        eq(result[:,0],np.ones(32))
        eq(result[:,1:],np.zeros((32,3)))
        eq(policy.similarity(x,q,row[:,::-1]),result[:,::-1])
        with self.assertRaises(AssertionError):
            policy.similarity(x,q,row+128)

    def test_objective_derivatives(self):
        rng = np.random.default_rng(38)
        design = rng.normal(size=(64,5))
        design[:,0] = 1.
        y = rng.random(64)<.2
        w = rng.normal(size=5)
        _,grad,h = policy.stats(design,y,w)
        self.assertTrue((np.linalg.eigvalsh(h)>0).all())
        for j,d in enumerate(np.eye(5)*1.e-5):
            a,b,_ = policy.stats(design,y,w+d)
            c,k,_ = policy.stats(design,y,w-d)
            self.assertAlmostEqual(grad[j],(a-c)/2.e-5,places=7)
            np.testing.assert_allclose(h[:,j],(b-k)/2.e-5,atol=1.e-7,rtol=0)

    def test_gradients_near_zero(self):
        rng = np.random.default_rng(18)
        x = rng.normal(size=(2048,4))
        y = x.sum(1)>0.
        spec = policy.fit(x,y)
        self.assertLess(spec['residual'],1.e-6)
        self.assertEqual(len(spec['beta']),5)
        self.assertTrue((spec['beta'][1:]>0).all())
        with self.assertRaises(AssertionError):
            policy.fit(np.zeros_like(x),y)
        with self.assertRaises(AssertionError):
            policy.fit(x,np.ones(2048,dtype=bool))

    def test_split_and_damaged_labels(self):
        n = 1536
        plan = dict(bank=np.array([np.arange(768),np.arange(768,1536)]),
                    query=np.tile(np.arange(n),(2,1)))
        parts = policy.split(plan)
        self.assertEqual(parts['fit'].shape,(2048,))
        self.assertEqual(parts['calibrate'].shape,(512,))
        rng = np.random.default_rng(13)
        x = rng.normal(size=(n*2,8))
        y = x[:,0]>0
        y[parts['calibrate']] = False
        a = policy.learn(x,y,parts)
        y[parts['reserve']] = ~y[parts['reserve']]
        x[parts['reserve']] += 18.
        b = policy.learn(x,y,parts)
        self.assertEqual(a,b)
        self.assertTrue(all(v['open']<=25 for k,v in a.items() if k!='Guard'))
        test = rng.normal(size=(112,8))
        v = policy.decide(test,a,{})
        audit.score(a,dict(**parts,features=x),y,*policy.shared.visibility(plan)[1:],
                    dict(features=test),v)
        for k in policy.RULES:
            eq(v[k][::-1],policy.decide(test[::-1],a,{})[k])

    def test_auc_and_gate(self):
        x = np.arange(60)//3
        y = np.arange(60)%2==0
        self.assertAlmostEqual(policy.auc(x,y),audit.auc(x,y))
        self.assertEqual(policy.auc(np.ones(60),y),.5)
        self.assertEqual(policy.auc(y.astype(float),y),1.)
        self.assertEqual(policy.checks(),11)
        self.assertEqual(len(policy.COLUMNS['Initial4']),len(policy.COLUMNS['Joint4']))
        self.assertEqual(len(policy.COLUMNS['Price4']),len(policy.COLUMNS['Joint4']))


if __name__=='__main__':
    unittest.main()
