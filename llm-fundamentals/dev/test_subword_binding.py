"""F372. Check ordered and unordered input paths before any updates."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import audit372
import binding_probe as probe
import binding_panel as panel
import binding_head as head


class Tests(unittest.TestCase):
    def test_balanced(self):
        probe.controls()

    def test_analytic_assignment(self):
        # A two-element assignment must maximize the dot product of differences.
        x=np.random.default_rng(7).normal(size=(256,2,32))
        q,r=panel.choices(256)
        a=probe.assignment(x,q,r,False)
        d=np.diff(probe.unit(x),axis=1).squeeze(1)
        b=(d[q,None]*d[r]).sum(-1)
        np.testing.assert_allclose(a[:,:,0]-a[:,:,1],b,atol=1e-14)

    def test_recount(self):
        rng=np.random.default_rng(372)
        n=256
        x=rng.normal(size=(n,2,32)).astype('f4')
        c=rng.normal(size=(n,2,128)).astype('f2')
        flip=rng.integers(2,size=n)
        roles=(np.arange(n)[:,None]%2)^np.arange(2)
        a=np.zeros_like(roles)
        v,z=probe.panel(c,dict(Random=x),a,roles,flip)
        s=np.arange(n)[:,None],flip[:,None]^np.arange(2)
        for k,feat in dict(Random=x,Supplied=roles,First=a).items():
            audit372.recount(z,k,v[k],c[s],feat[s],roles[s])

    def test_pairing(self):
        x,y=panel.batches(np.random.default_rng(3),np.arange(128),np.arange(200),16,12)
        self.assertEqual(x.shape,(16,2,12,8))
        for (a,b),ii in zip(x,y):
            np.testing.assert_array_equal(a[:,0],b[ii,0])
            self.assertTrue((a[:,0]!=b[(ii+1)%12,0]).all())
            self.assertFalse(np.isin(a[:,0],np.r_[a[:,1:],b[:,1:]]).any())

    def test_pilot(self):
        rng=np.random.default_rng(801)
        x=np.broadcast_to(np.eye(64),(32,2,64,64)).copy()
        y=np.stack([rng.permutation(64) for i in range(32)])
        for j,ix in enumerate(y):
            x[j,1,ix]=x[j,0]
        self.assertEqual(probe.pilot(x,y),dict(rate=1.,ties=0))
        self.assertEqual(probe.pilot(x,(y+1)%64)['rate'],0.)
        self.assertEqual(probe.pilot(x*0+1,y),dict(rate=1/64,ties=2048))

    def test_loss(self):
        z=torch.eye(12)
        y=torch.tensor([1,0,9,7,8,2,11,10,4,6,5,3])
        a=torch.stack((z,z[y.argsort()]))
        f=torch.nn.Identity()
        good=head.train_loss(f,a,y)
        bad=head.train_loss(f,a,(y+1)%12)
        self.assertLess(good.item(),.001)
        self.assertGreater(bad.item(),10)
        # Both the row and column normalization contribute.
        a[1,:,1]*=.2
        a[0,:,8]*=.3
        a[1,4,3]=.5
        r,s=F.normalize(a,dim=-1)
        v=r@s.T/.07
        expected=-(v.log_softmax(1)+v.log_softmax(0))[torch.arange(12),y].mean()/2
        self.assertAlmostEqual(head.train_loss(f,a,y).item(),expected.item(),places=5)

    def test_start(self):
        m,n=head.network(),head.network()
        for x,y in zip(m.parameters(),n.parameters()):
            self.assertTrue(torch.equal(x,y) and x is not y)
        lr=head.rates()
        self.assertEqual(len(lr),1024)
        self.assertTrue((np.diff(lr)<0).all())
        np.testing.assert_allclose(lr[[0,-1]],[.0015,.00015])


if __name__=='__main__':
    unittest.main()
