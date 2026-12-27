import torch
import unittest
from small_specialist import Tiny, te, bpb


class TestTiny(unittest.TestCase):
    def test_dimensions(self):
        torch.set_num_threads(2)
        net = Tiny()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 99392)
        self.assertEqual(te.model_hash(net),te.model_hash(Tiny()))
        x=torch.arange(129).view(1,129)
        pred=net(x[:,:-1])[0]
        self.assertEqual(pred.shape,(1,128,256))
        other=x.clone()
        other[:,50:]=10
        torch.testing.assert_close(pred[:,:50],net(other[:,:-1])[0][:,:50])
        self.assertAlmostEqual(float(torch.nn.functional.cross_entropy(
            pred.detach().flatten(0,1),x[:,1:].flatten())/torch.log(torch.tensor(2.))),bpb(net,x),places=5)
        opt=torch.optim.AdamW(net.parameters())
        te.train_step(net,opt,x,64)
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters()))
