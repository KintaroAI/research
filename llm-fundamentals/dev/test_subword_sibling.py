import unittest
import numpy as np
import torch
import sibling_tree as net
import sibling_probe as probe


class Sibling(unittest.TestCase):
    def test_pairing(self):
        y=torch.arange(128)[:,None].repeat(1,512)
        for shift in (False,True):
            other=net.align(y,shift)[:,0]
            np.testing.assert_array_equal(other.numpy(),((np.arange(128)^1)-4*int(shift))%128)

    def test_target(self):
        x=torch.randn(32,512,requires_grad=True)
        z=net.targets(x)
        self.assertFalse(z.requires_grad)
        torch.testing.assert_close(z.norm(dim=-1),torch.ones(32))
        torch.testing.assert_close(z,net.targets(x+2),atol=1e-6,rtol=1e-4)

    def test_directions(self):
        x=np.eye(512)[:32].reshape(8,2,2,512)
        a=x[:,:,::-1].copy()
        self.assertTrue(np.all(probe.neighbor_hits(a,x)==1))
        self.assertFalse(probe.neighbor_hits(np.roll(a,1,axis=0),x).any())
        self.assertTrue(np.all(probe.neighbor_hits(0*a,x)==.125))

    def test_controls(self):
        probe.controls()

    def test_rank(self):
        self.assertAlmostEqual(probe.dim(np.eye(9)),8)
        self.assertEqual(probe.dim(np.ones((9,3))),0)

    def test_ema(self):
        m=net.Student(torch.nn.Linear(4,2))
        before=m.teacher.weight.clone()
        with torch.no_grad():m.tree.weight.add_(1.)
        m.track()
        self.assertFalse(m.teacher.weight.requires_grad)
        torch.testing.assert_close(m.teacher.weight,before+net.EMA)

    def test_draws(self):
        prior=net.STEPS
        try:
            net.STEPS=3
            train=np.arange(6000,dtype='<u2')
            offsets,rows,lr=net.schedule(train)
            x,y=rows.reshape(-1,2,64).transpose(1,0,2)
            np.testing.assert_array_equal(x,offsets[:,None]+np.arange(64))
            self.assertGreaterEqual((x!=y).sum(),96*8-2)
            self.assertTrue(((x!=y).sum(1)<=8).all())
        finally:
            net.STEPS=prior


if __name__=='__main__':unittest.main()
