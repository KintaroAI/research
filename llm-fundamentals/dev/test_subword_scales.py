"""Test group layout, distance weights and decision boundaries without a GPU."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
import scale_heads as task


class Test(unittest.TestCase):
    def test_decision(self):task.controls()

    def test_gradient(self):
        torch.manual_seed(1)
        m=task.rel.Student(torch.nn.Identity())
        for n in (64,128):
            a=torch.randn(n,512,requires_grad=True)
            b=task.net.targets(torch.randn(n,512))
            m.zero_grad(set_to_none=True)
            total,x,y,z=task.compare(m,a,b)
            torch.testing.assert_close(total,.1*x+y+z)
            total.backward()
            for t in [a,m.predictor[0].weight,m.previous[0].weight,m.key[1].weight]:
                assert t.grad.norm()>0 and torch.isfinite(t.grad).all()

    def test_layout(self):
        vocab=[b'a',b'\n',b'\n\n']
        x=np.zeros(100000,dtype='<u2')
        x[::211]=2
        with patch.object(task,'STEPS',512):
            start,t,rate=task.schedule(x,vocab,True)
            self.assertEqual(len(start),8192)
            self.assertEqual(t.shape,(512,32,128))
            self.assertTrue((t[:,:,:64]==0).all())
            self.assertTrue((np.count_nonzero(t[:,:,64:],2)<=8).all())
            self.assertEqual(len(rate),512)


if __name__=='__main__':unittest.main()
