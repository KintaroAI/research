"""F368. Cover every order, assign names without using labels and check score axes."""
from types import SimpleNamespace
import re
import unittest
import numpy as np

import attachment_panel as panel
import attachment_probe as probe


class Words:
    def __init__(self):
        self.ids={}

    def encode(self,text):
        tokens=re.findall(r' [A-Za-z]+|[.]',text)
        return SimpleNamespace(ids=[self.ids.setdefault(w,len(self.ids)) for w in tokens])

    def decode(self,ids):
        words=list(self.ids)
        return ''.join(words[i] for i in ids)


class Passages(unittest.TestCase):
    def setUp(self):
        self.tok=Words()
        self.data,self.text=panel.assemble(self.tok)
        self.x=self.data['ids']

    def test_roles(self):
        expected=np.indices(panel.SHAPE)[-1]
        flipped=self.x.copy()
        flipped[:,[0,8]]=flipped[:,[8,0]]
        actual=panel.oracle(flipped,self.data['actors'],self.data['tails'])
        np.testing.assert_array_equal(actual,1-expected)
        flipped[1,2]=9999
        with self.assertRaises(ValueError):
            panel.oracle(flipped,self.data['actors'],self.data['tails'])

    def test_order(self):
        actors=self.data['actors']
        y=panel.actor_order(self.x,actors)
        np.testing.assert_array_equal(y,panel.actor_order(np.roll(self.x,8,axis=1),actors))
        np.testing.assert_array_equal(y,panel.actor_order(y,actors))
        for r in y:
            self.assertLess(self.tok.decode([r[0]]),self.tok.decode([r[8]]))

    def test_positions(self):
        z=probe.counted(self.x)
        self.assertTrue((z.sum(1)==16).all())
        self.assertEqual(probe.score(z)[0]['ties'],512)
        first=probe.counted(self.x[:,:1])
        self.assertEqual(probe.score(first)[0]['orders'],[1.,0.])

    def test_hidden(self):
        z=self.data['hidden']
        self.assertEqual(probe.score(z)[0]['ties'],512)
        self.assertTrue(((z!=self.x).sum(1)==2).all())


class Measure(unittest.TestCase):
    def test_boundaries(self):
        probe.controls()

    def test_permutation(self):
        x=np.random.default_rng(3689).normal(size=(panel.N,5))
        scores,z=probe.score(x)
        for j in (0,5,17,254,255):
            changed=x.reshape(*panel.SHAPE,-1).copy()
            for i,bit in enumerate(f'{j:08b}'):
                if bit=='1':
                    a=changed[i,:,:,1]
                    a[:]=a[...,::-1,:].copy()
            rate=probe.score(changed)[0]['rate']
            self.assertEqual(rate,z['null'][j])
        self.assertAlmostEqual(scores['rate'],np.mean(scores['orders']))
        self.assertAlmostEqual(scores['rate'],np.mean(scores['ways']))

    def test_symmetric(self):
        x=np.random.default_rng(3688).normal(size=(panel.N,8))
        sim=probe.similarity(x)
        np.testing.assert_allclose(sim[:,:,:,0],sim[:,:,:,1].swapaxes(3,4).swapaxes(5,6))
        sub=np.broadcast_to(np.array([[.5,.5],[0.,1.]]),sim.shape)
        s,_=probe.measure(sub)
        self.assertEqual(s['rate'],.75)
        self.assertEqual(s['ties'],256)

    def test_center(self):
        rng=np.random.default_rng(3687)
        shape=panel.SHAPE+(25,)
        x=rng.normal(size=shape)
        offset=rng.normal(size=(8,1,2,1,1,1,25))
        np.testing.assert_allclose(probe.centered(x),probe.centered(x+offset),atol=1e-10)
        x[0]=np.nan
        with self.assertRaises(AssertionError):
            probe.centered(x)


if __name__=='__main__':
    unittest.main()
