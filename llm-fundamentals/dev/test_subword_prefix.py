"""F293 evaluation geometry and direct adapter tests without fitting on text."""
import unittest
import numpy as np
import torch

import prefix_adapter as adapter
import prefix_probe as probe
from subword_model import Reader


class Tests(unittest.TestCase):
    def test_order(self):
        starts,order,rates = adapter.schedule(1000)
        self.assertEqual(len(starts),131072)
        self.assertTrue((starts<=424).all())
        for block in order.reshape(8,-1):
            np.testing.assert_array_equal(np.sort(block),np.arange(len(starts)))
        self.assertEqual(rates.argmax(),255)

    def test_geometry(self):
        x = np.zeros((1,2,2,604),dtype='i8')
        x[0,1,:,115] = 1
        x[0,:,1,600] = 1
        r = dict(lo=[[600]*2]*2,end=[[601]*2]*2,cue=[[115,116]]*2,token_gap=484)
        y,t,c = probe.names([r],x)
        self.assertEqual(y.shape,(1,2,544))
        self.assertEqual(c[0],59)
        self.assertEqual(t[0].tolist(),[[0,1],[0,1]])
        x[0,1,:,599] = 1
        with self.assertRaises(AssertionError):
            probe.names([r],x)

    def test_metrics(self):
        x = np.stack([np.eye(2),-np.eye(2),np.ones((2,2))])
        np.testing.assert_array_equal(probe.hits(x),[True,False,False])
        np.testing.assert_array_equal(probe.influence(x),[1,-1,0])
        self.assertEqual(probe.interval(np.ones(3))['ci95'],[1.,1.])

    def test_units(self):
        self.assertEqual(8*96*8//14+32,probe.TAILS['Packed'])
        wm = np.zeros((16,1024),dtype='u1')
        wm[3].view('<f2')[:] = 1
        a = adapter.values('Mean',wm,'cpu')
        self.assertEqual(a.shape,(2,8,512))
        self.assertEqual(a[0,3].sum().item(),512)
        v = adapter.values('Hybrid',np.zeros((16,96),dtype='u1'),'cpu')
        self.assertEqual(v.shape,a.shape)
        self.assertTrue((v<0).all())

    def test_isolation(self):
        torch.manual_seed(0)
        lm = Reader(layers=1).requires_grad_(False)
        m = adapter.fresh()
        v = torch.randn(2,8,512)
        t = torch.zeros(2,63,dtype=torch.long)
        a = adapter.logits(lm,m,v,t,32)
        alt = t.clone()
        alt[:,32:] = 1
        b = adapter.logits(lm,m,v,alt,32)
        self.assertTrue(torch.equal(a[:,0],b[:,0]))
        self.assertFalse(torch.equal(a[:,1],b[:,1]))
        a[:,0,0].sum().backward()
        self.assertTrue(all(p.grad is None for p in lm.parameters()))
        self.assertTrue(all(p.grad.norm()>0 for p in m.parameters()))

    def test_frozen_alignment(self):
        x = torch.randint(0,128,(4,64))
        lm = Reader(layers=1).requires_grad_(False)
        torch.testing.assert_close(adapter.logits(lm,None,None,x,1),lm(x)[:,-1:],atol=2e-6,rtol=0.)


if __name__=='__main__':
    unittest.main()
