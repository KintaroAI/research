"""Synthetic F00077 tests. No experiment inputs required."""
import math
import unittest

import numpy as np

import hidden_context as run


class HiddenContext(unittest.TestCase):
    def test_budget_and_first(self):
        a = (run.BUDGET-64)//2
        self.assertEqual(run.memory({'Detected1':bytes(a),'Detected2':bytes(a)})['age'],run.BUDGET)
        with self.assertRaises(AssertionError):
            run.memory({'Detected1':bytes(a+1),'Detected2':bytes(a)})
        before = np.reshape(run.prior(None,1/32),(2,9))
        np.testing.assert_array_equal(before[:,:8],0.)
        np.testing.assert_array_equal(before[:,8],.5)
        likelihood = np.r_[np.full(9,.3),np.full(9,.7)]
        p,packed,change = run.observe(before.ravel(),likelihood)
        self.assertAlmostEqual(p,.5)
        self.assertEqual(len(packed),64)
        self.assertEqual(change,0.)
        nxt = np.reshape(run.prior(packed,1/32),(2,9))
        np.testing.assert_allclose(nxt[:,0],[.7/32,.3/32])
        np.testing.assert_allclose(nxt[:,8],[.3*31/32,.7*31/32])

    def test_all_paths(self):
        rng = np.random.default_rng(5)
        probs = rng.uniform(.03,.82,(11,2,9))
        for h in (1/256,1/32,.5):
            losses,priors,switched = run.age_filter(probs,h)
            paths = [(.5,0,8),(.5,1,8)]
            for t,values in enumerate(probs):
                grouped = np.zeros((2,9))
                for w,tree,depth in paths:
                    grouped[tree,depth] += w
                np.testing.assert_allclose(grouped,priors[t],atol=8e-8,rtol=0)
                actual = [(w*values[j,d],j,d) for w,j,d in paths]
                p = math.fsum(x[0] for x in actual)
                self.assertAlmostEqual(losses[t],-math.log2(p),places=6)
                q = math.fsum(x[0] for x in actual if x[2]==0)/p
                self.assertAlmostEqual(switched[t],q,places=6)
                paths = []
                for score,j,d in actual:
                    paths.extend(((score/p*h,1-j,0),(score/p*(1-h),j,min(d+1,8))))

    def test_equal_emissions(self):
        p = np.random.default_rng(4).uniform(.01,.5,(512,2,1))
        repeat = np.repeat(p,9,axis=2)
        for rate in run.RATES:
            scores,pref,states,_ = run.evaluate(repeat,rate)
            np.testing.assert_allclose(scores['Age'],scores['Carry'],atol=1e-6,rtol=0)
            np.testing.assert_allclose(states[:,1].sum(1),pref,atol=1e-6,rtol=0)
        with self.assertRaises(AssertionError):
            run.age_filter(np.full((512,2,9),np.nan),1/256)

    def test_depth_and_normalization(self):
        x = run.f76.st.samples(b'and he came by and by then went there or here '*6)
        image,_ = run.f76.compress(x,2048)
        examples = np.tile(x[:1],(27,1))
        examples[:,8] = np.arange(27)
        p = run.probabilities(image,examples)
        np.testing.assert_allclose(p.sum(0),1.,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(-np.log2(p[:,8]),run.pc.predict(image,examples)[0])
        for d in range(8):
            changed = examples.copy()
            changed[:,:8-d] = (changed[:,:8-d]+7)%27
            np.testing.assert_array_equal(run.probabilities(image,changed)[:,:d+1],p[:,:d+1])

    def test_before_observation(self):
        x = np.random.default_rng(1).uniform(.003,.93,(256,2,9))
        for rate in run.RATES:
            a,p,w,post = run.evaluate(x,rate)
            for j in (0,1,7,8,16,99,255):
                y = x.copy()
                y[j:] = .1
                b,q,v,changed = run.evaluate(y,rate)
                np.testing.assert_array_equal(w[:j+1],v[:j+1])
                np.testing.assert_array_equal(p[:j+1],q[:j+1])
                for k in a:
                    np.testing.assert_array_equal(a[k][:j],b[k][:j])
                np.testing.assert_array_equal(post[:j],changed[:j])

    def test_gates(self):
        def decision(width,gain,equal,s,early):
            def entry(x):
                return dict(scores=dict(Carry=2+x,Age=2.,Equal=2+equal,Pooled=2.1))
            groups = dict(all=entry(gain),S=entry(s),G=entry(2*gain-s),first8=entry(early),
                          later=entry(.0001))
            return run.decisions(groups,width)
        self.assertTrue(decision(32,.021,.021,-.009,.045)['passed'])
        self.assertFalse(decision(32,.021,.021,-.009,.045)['explanation'])
        self.assertFalse(decision(32,.021,.019,-.009,.052)['passed'])
        self.assertFalse(decision(32,.021,.021,-.014,.052)['passed'])
        self.assertTrue(decision(256,-.004,-.12,.0,.052)['passed'])
        self.assertFalse(decision(256,-.006,-.12,-.006,.052)['passed'])


if __name__=='__main__':
    unittest.main()
