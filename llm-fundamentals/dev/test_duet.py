import unittest
import tempfile
from pathlib import Path
import duet as d
from duet import torch, v


class PairedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(937)
        self.x = torch.randint(65,(5,129))
        self.p = v.Writer(48).eval().requires_grad_(False)
        n = v.Writer(48)
        self.group = d.connect(v.fork([(n,v.optimizer(n))],2932),'parent')

    def test_zero_identity(self):
        net,opt,link = self.group[0]
        x = self.x[:,:-1]
        torch.testing.assert_close(net(x),d.logits(net,x,link,d.message(self.p,x)),rtol=0,atol=0)
        torch.testing.assert_close(net(x),d.logits(net,x,link),rtol=0,atol=0)
        self.assertEqual(link.weight.numel(),2304)

    def test_causal(self):
        net,opt,link = self.group[0]
        torch.nn.init.normal_(link.weight)
        x = self.x[:,:-1]
        y = x.clone()
        y[:,75:] = 4
        def pred(a):
            return d.logits(net,a,link,d.message(self.p,a))
        torch.testing.assert_close(pred(x)[:,:75],pred(y)[:,:75],rtol=0,atol=0)
        self.assertFalse(torch.equal(pred(x),pred(y)))

    def test_parent_and_idle_child(self):
        before = [p.clone() for p in self.p.parameters()]
        idle = [p.detach().clone() for p in self.group[1][0].parameters()]
        d.tick(self.group,self.x,torch.zeros(5),d.message(self.p,self.x[:,:-1]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,self.p.parameters())))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(idle,self.group[1][0].parameters())))
        self.assertFalse(len(self.group[1][1].state))
        self.assertTrue(self.group[0][2].weight.any())
        self.assertFalse(self.group[1][2].weight.any())


class TestForecast(unittest.TestCase):
    def test_mix_before_scoring(self):
        import duet_score as s
        logits = torch.tensor([[[[.9,.1],[.1,.9]]]]).log()
        bpc = s.surprise(logits,torch.tensor([[0]]))
        self.assertAlmostEqual(bpc.item(),1.,6)
        self.assertEqual(bpc.shape,(1,1))

    def test_temperature(self):
        import duet_score as s
        x = torch.tensor([.8,.2],dtype=torch.double).log().view(1,1,1,2).repeat(1,5,1,1)
        self.assertEqual(s.calibrate(x,torch.tensor([[0,0,0,0,1]])),1.)
