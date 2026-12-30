"""Synthetic arrays only. The F226 verifier has no dependence on PyTorch."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import bridge_blend as b


class Blend(unittest.TestCase):
    def test_probability_semantics(self):
        self.assertLess(b.hand(),1e-12)
        a,c = np.log([[.9,.1,.6,1.],[.1,.9,.6,1.]])
        v = b.mix(a,c,.5)
        np.testing.assert_allclose(v,np.log([.5,.5,.6,1.]))
        self.assertEqual(v[-1],0.)
        self.assertAlmostEqual(np.exp(v.sum()),.15)
        self.assertNotAlmostEqual(np.exp(v.sum()),(np.exp(a.sum())+np.exp(c.sum()))/2)
        with self.assertRaises(ValueError):
            b.mix(a,c,1.01)

    def test_only_source_swaps(self):
        a = np.arange(-32,0,dtype=float).reshape(2,2,2,4)
        c = a[::-1].copy()
        np.testing.assert_array_equal(b.mix(a,c,0),a)
        np.testing.assert_array_equal(b.mix(a,c,1),c)
        z = b.mix(a,c,.1,True)
        for i in range(2):
            for candidate in range(2):
                exact = .9*np.exp(a[:,i,candidate])+.1*np.exp(c[:,1-i,candidate])
                np.testing.assert_allclose(np.exp(z[:,i,candidate]),exact)

    def test_letter_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.npz'
            rows = [dict(pair=['Tom','Sam'],target=7100)]
            pos = np.tile(np.arange(7099,7103),(4,1))
            lp = -np.ones((1,2,2,4))
            lp[...,3] = 0
            endpoint = lp.sum(-1)/b.LN2
            def check():
                np.savez(path,letters=lp,positions=pos)
                return b.read_letters(path,rows,'Last4',dict(sha=b.digest(path)),endpoint)
            np.testing.assert_array_equal(check(),lp)
            pos[0,0]+=1
            with self.assertRaises(AssertionError):
                check()
            pos[0,0]-=1
            lp[0,0,1,3] = -.2
            with self.assertRaises(AssertionError):
                check()
            lp[...,3] = 0
            endpoint[0,1,1]+=1e-10
            with self.assertRaises(AssertionError):
                check()

    def test_preservation_and_far(self):
        for medium,far,cost,bound,primary,full in [
                (95,50,-.1,.01,True,False),(95,80,-.1,.01,True,True),
                (95,49,-.1,.01,False,False),(94,80,-.1,.01,False,False),
                (95,80,0,.01,False,False),(95,80,-.1,0,False,False)]:
            records = {}
            for seed in b.source.SEEDS:
                chosen = seed=='1462'
                m = dict(both=medium if chosen else 100)
                f = dict(both=far if chosen else 110,ci=[bound if chosen else .2,.4],
                         correct_delta=cost if chosen else -.5)
                ref = dict(medium=dict(both=100),far=dict(both=100))
                records[seed] = dict(Base=ref,Last4=ref,Dense=ref,Mix10=dict(medium=m,far=f))
            result = b.decide(records)
            self.assertEqual(result['decision']=='success',primary)
            self.assertEqual(result['full']=='success',full)

    def test_independent_recount(self):
        rng = np.random.default_rng(226)
        payload = {}
        for seed in b.source.SEEDS:
            a,c,d = -rng.uniform(.1,8,(3,256,2,2,4))
            for group in (a,c,d):
                group[::2,:,:,3]=0
                group[1::2,:,1,0]=group[1::2,:,0,0]
            payload[seed] = a,c,d.sum(-1)/b.LN2
        scores = b.evaluate(payload)
        b.verify(payload,scores)
        self.assertEqual(scores['results']['1461']['Base']['far']['lost'],0)
        scores['results']['1461']['Mix10']['far']['correct_bits']+=.125
        with self.assertRaises(AssertionError):
            b.verify(payload,scores)


if __name__=='__main__':
    unittest.main()
