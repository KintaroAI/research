"""F434. Synthetic controls independent of the two readers."""
import unittest

import numpy as np
import torch

import lexmap_match as match
import lexmap_score as test
import subword_lexmap as exp


class TestLexmap(unittest.TestCase):
    def test_isometry_and_bounds(self):
        exp.checks()

    def test_shape_shuffle(self):
        rng = np.random.default_rng(90)
        x,y = rng.normal(size=(2,300,16))
        a,b = rng.permutation(len(x)),rng.permutation(len(y))
        for fit,other in zip(match.unpaired(x,y),match.unpaired(x[a],y[b]),strict=True):
            i,j,w = fit
            m,n,q = other
            self.assertEqual(set(zip(i,j)),set(zip(a[m],b[n])))
            np.testing.assert_allclose(w,q,rtol=0,atol=1.e-10)

    def test_affine_identity_and_literal(self):
        torch.manual_seed(109)
        wire = torch.randn(10,2,256).half()
        matrix = np.eye(257,256)
        self.assertTrue(torch.equal(exp.mapped(wire,matrix),wire))
        matrix[-1,0] = 1.
        alt = exp.mapped(wire,matrix)
        self.assertTrue(torch.equal(alt[:,1],wire[:,1]))
        self.assertTrue(torch.equal(alt[:,0,0],wire[:,0,0]+1.))

    def test_dictionary_isolation(self):
        ids,x,y = match.plan()
        self.assertFalse(len(np.intersect1d(ids[:2048],ids[2048:])))
        rng = np.random.default_rng(90)
        x,y = rng.normal(size=(2,10000,16))
        first = dict(match.dictionary(x,y))
        x[2048:] += .1
        second = dict(match.dictionary(x,y))
        for name,w in first.items():
            self.assertEqual(np.array_equal(w,second[name]),not name.endswith('10000'))

    def test_recovery(self):
        cost = {k:np.full((40,16),v) for k,v in
                [('Own',2.),('Swap',3.),('Constant',2.5),('Wrong',2.3),('Shift',3.1),
                 ('Adapted',1.9),('Ridge2048',2.15)]}
        result = test.assess(cost,{'Ridge2048':np.ones(40)},np.arange(40)%2==1)
        a = result['Ridge2048']
        self.assertAlmostEqual(a['recovered'],.85)
        self.assertEqual(a['decision'],'success')
        self.assertAlmostEqual(a['effects']['excluded']['mean'],.85)
        self.assertAlmostEqual(a['effects']['excess']['mean'],.05)


if __name__=='__main__':
    unittest.main()
