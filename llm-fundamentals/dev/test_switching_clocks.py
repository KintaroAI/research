"""Synthetic checks of F00073 scheduling, evidence order and decisions."""
from collections import Counter
import math
import unittest

import numpy as np

import switching_clocks as exp


class ClockTests(unittest.TestCase):
    def test_schedule(self):
        probes = dict(S=bytes(range(256))*256,G=bytes(reversed(range(256)))*256)
        for mode in exp.SCHEDULES:
            by_start = []
            for first in 'SG':
                raw,labels,spans = exp.stream(probes,mode,first)
                self.assertEqual(['SG'[j] for j,n in spans],list((first+'GS'[int(first=='G')])*(len(spans)//2)))
                ordered = []
                for src,k in enumerate('SG'):
                    self.assertEqual(np.frombuffer(raw,np.uint8)[labels==src].tobytes(), probes[k])
                    lens = [n for j,n in spans if j==src]
                    ordered.append(lens.copy())
                    for i in range(4):
                        width = int(mode) if mode.isnumeric() else dict(long=[256,32],short=[32,256])[mode][i%2]
                        count = 16384//width
                        here,lens = lens[:count],lens[count:]
                        self.assertEqual(sum(here),16384)
                        if mode.isnumeric():
                            self.assertEqual(set(here),{width})
                        else:
                            self.assertTrue(all(0<abs(n-width)<=width//2 for n in here))
                            self.assertEqual(Counter(here),Counter(2*width-x for x in here))
                    self.assertFalse(lens)
                by_start.append(ordered)
            self.assertEqual(*by_start)

    def test_first_two(self):
        probs = np.array([[.05,.45],[.1,.8],[.5,.1]])
        losses,priors,w = exp.predict(-np.log2(probs))
        np.testing.assert_allclose(w[:2],1/3)
        q = np.array([.9-.8/256,.9-.8/32,.5])
        np.testing.assert_allclose([priors[k][1] for k in exp.FIXED],q)
        p = .1+.7*q
        expect = (1-1/1024)*p/sum(p)+1/(3*1024)
        np.testing.assert_allclose(w[2],expect)
        self.assertAlmostEqual(losses['Adaptive'][1],-math.log2(p.mean()))
        self.assertAlmostEqual(priors['Adaptive'][2],np.dot(expect,[priors[k][2] for k in exp.FIXED]))

    def test_causal(self):
        costs = np.random.default_rng(1001).uniform(.1,15,(1000,2))
        a,p,w = exp.predict(costs)
        for i in (0,1,8,31,32,33,256,511,999):
            changed = costs.copy()
            changed[i:] = 16-costs[i:]
            b,q,z = exp.predict(changed)
            np.testing.assert_array_equal(w[:i+1],z[:i+1])
            for k in exp.METHODS:
                np.testing.assert_array_equal(p[k][:i+1],q[k][:i+1])
                np.testing.assert_array_equal(a[k][:i],b[k][:i])

    def test_probability_averages_and_bound(self):
        n = 4096
        for costs in (np.ones((n,2)),np.tile([.1,31.],(n,1)),
                      np.random.default_rng(1002).exponential(size=(n,2))*6):
            loss,prior,w = exp.predict(costs)
            if np.all(costs==1):
                np.testing.assert_allclose(w,1/3)
                for v in prior.values():
                    np.testing.assert_allclose(v,.5)
            probs = np.exp2(-np.column_stack([loss[k] for k in exp.FIXED]))
            np.testing.assert_allclose(np.exp2(-loss['Average']),probs.mean(1))
            np.testing.assert_allclose(np.exp2(-loss['Adaptive']),(probs*w).sum(1))
            self.assertLessEqual(loss['Adaptive'].mean()-min(loss[k].mean() for k in exp.FIXED),
                                 exp.bound(n)+1e-12)
        for v in (-1,np.nan,np.inf):
            with self.assertRaises(ValueError):
                exp.predict(np.array([[1.,v]]))

    def test_independent_gates(self):
        def case(gain,gain_g):
            def scores(delta):
                return dict(best='Fast',scores=dict(Slow=1.1,Fast=1.,Equal=1.003,Adaptive=1.-delta))
            return dict(groups=dict(all=scores(gain),S=scores(2*gain-gain_g),G=scores(gain_g)))
        samples = {'32-G':case(.004,.004),'long-S':case(.008,-.004)}
        self.assertTrue(exp.decide(samples)['adaptive'] and exp.decide(samples)['short'])
        samples['long-S'] = case(.008,-.02)
        self.assertFalse(exp.decide(samples)['adaptive'])
        samples['long-S'] = case(.004,.004)
        self.assertFalse(exp.decide(samples)['adaptive'])
        samples['long-S'] = case(.01,.01)
        samples['32-G'] = case(-.004,-.004)
        self.assertFalse(exp.decide(samples)['short'])
        self.assertTrue(exp.decide(samples)['adaptive'])


if __name__=='__main__':
    unittest.main()
