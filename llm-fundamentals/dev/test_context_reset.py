"""F00088 path enumeration, causal state, matched counts and gates."""
import unittest

import numpy as np

import context_reset as cr


class TestReset(unittest.TestCase):
    def test_marginals(self):
        self.assertEqual(cr.prior(None),cr.f77.FIRST)
        h = 1/256
        for tree in range(2):
            for length in range(1,9):
                q = np.zeros((2,8))
                q[tree,length-1] = 1
                p = np.array(cr.prior(cr.f77.STATE.pack(*q.ravel()))).reshape(2,9)
                self.assertEqual(p[:,0].sum(),h)
                self.assertEqual(p[1-tree].sum(),h)
                self.assertEqual(p[1-tree,0],h*h)
                self.assertEqual(p[tree,length],(1-h)**2)
                self.assertEqual(np.count_nonzero(p),4)

    def test_paths(self):
        x = np.random.default_rng(2026).uniform(.002,.99,size=(7,2,9))
        losses,priors = cr.separate(x)
        paths = [(0,8,.5),(1,8,.5)]
        for t in range(len(x)):
            before = np.zeros((2,9))
            for k,d,weight in paths:
                before[k,d] += weight
            total = sum(w*x[t,k,d] for k,d,w in paths)
            np.testing.assert_allclose(priors[t],before,atol=1e-7,rtol=0)
            self.assertAlmostEqual(-np.log2(total),losses[t],delta=1e-6)
            after = []
            for k,d,w in paths:
                for j in (0,1):
                    for depth in (0,min(d+1,8)):
                        p = (255 if k==j else 1)*(255 if depth else 1)/65536
                        after.append((j,depth,w*x[t,k,d]*p/total))
            paths = after

    def test_switches(self):
        self.assertEqual(cr.flips(np.array([.5,.49,.51,.5,.501,.6])),3)
        # Both history rules have the same tree prior for history-independent forecasts.
        x = np.random.default_rng(77).uniform(.02,.97,size=(500,2,1))
        x = np.repeat(x,9,axis=2)
        a,q = cr.separate(x)
        b,w,_,_ = cr.f77.evaluate(x,256)
        np.testing.assert_allclose(q[:,1].sum(1),w,atol=1e-6,rtol=0)
        np.testing.assert_allclose(a,b['Carry'],atol=1e-6,rtol=0)

    def test_causal(self):
        x = np.random.default_rng(19).uniform(.02,.97,size=(32,2,9))
        old,before = cr.separate(x)
        for pos in (0,1,8,31):
            new = x.copy()
            new[pos:] = 1.-new[pos:]
            changed,q = cr.separate(new)
            np.testing.assert_array_equal(changed[:pos],old[:pos])
            np.testing.assert_array_equal(q[:pos+1],before[:pos+1])

    def test_component_weighting(self):
        def stream(n,advantage):
            scores = {k:np.ones(n) for k in cr.REFS}
            scores['Separate'] = scores['Age']-advantage
            trace = dict(cuts=np.empty(0,int),short=np.zeros(n),age_short=np.zeros(n),
                         Separate=scores['Separate'],carry_tree=np.zeros(n),age_tree=np.ones(n),
                         separate_tree=np.zeros(n))
            return cr.measure(scores,trace)
        pair = cr.combine(stream(9,.25),stream(27,-.25))
        self.assertEqual(pair['groups']['all']['saved']['Carry'],-.125)
        self.assertEqual(pair['flips']['Age'],0)
        self.assertEqual(pair['rows'],36)

    def test_decision(self):
        def entry():
            return dict(groups={g:dict(saved=dict(Carry=.05,Age=.02))
                                for g in ('all','first8','later')})
        cases = {'Solo-S':entry(),'Solo-G':entry()}
        pools = {}
        for n in (32,256):
            for i in (0,1):
                for k in ('Words','Fixed'):
                    stem = f'-{n}-{i}-{k}'
                    pools['SG'+stem] = dict(Within=entry(),Across=entry())
                    for label in ('SS','GG','SG','GS'):
                        cases[label+stem] = entry()
        def outcome():
            return cr.decision('SG',cases,pools)
        self.assertTrue(outcome()['passed'] and outcome()['mechanism'])
        self.assertEqual(len(outcome()['checks']['protection']),52)
        pools['SG-32-1-Fixed']['Within']['groups']['later']['saved']['Age'] = .019
        self.assertTrue(outcome()['passed'])
        self.assertFalse(outcome()['mechanism'])
        pools['SG-32-0-Words']['Across']['groups']['all']['saved']['Carry'] = .00499
        self.assertFalse(outcome()['benefit'])
        self.assertTrue(outcome()['protection'])
        cases['GS-256-1-Words']['groups']['all']['saved']['Carry'] = -.010001
        self.assertFalse(outcome()['protection'])
        cases['GS-256-1-Words'] = entry()
        cases['Solo-G']['groups']['all']['saved']['Age'] = -.005001
        self.assertFalse(outcome()['protection'])
