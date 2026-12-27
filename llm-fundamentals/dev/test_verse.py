import copy
import unittest
from verse_model import Writer, torch, optimizer, fork, tick, inspect


class WriterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(124)
        self.rows = torch.randint(65,(4,129))
        net = Writer(48)
        self.single = [(net,optimizer(net))]

    def test_shape_and_causality(self):
        net = self.single[0][0]
        self.assertEqual(sum(p.numel() for p in net.parameters()),68801)
        self.assertEqual(sum(p.numel() for p in Writer(136).parameters()),482049)
        x = self.rows.clone()
        x[:,33:] = 0
        torch.testing.assert_close(net(x[:,:128])[:,:32],net(self.rows[:,:128])[:,:32])

    def test_zero_logits(self):
        for p in self.single[0][0].parameters():
            p.data.zero_()
        bpc,_ = inspect(self.single,self.rows)
        self.assertAlmostEqual(bpc,6.022367813,5)

    def test_dormant_copy(self):
        tick(self.single,self.rows)
        copies = fork(self.single,2923)
        saved = copy.deepcopy(copies)
        for p,a,b in zip(self.single[0][0].parameters(),copies[0][0].parameters(),copies[1][0].parameters()):
            torch.testing.assert_close(p,(a+b)*.5)
        w,_ = tick(copies,self.rows,torch.tensor([[True,False]]*4))
        self.assertEqual(w.sum(),0)
        for i in range(2):
            net,opt = copies[i]
            ref,old = saved[i]
            self.assertEqual(len(opt.state),len(list(net.parameters())))
            for p,q in zip(net.parameters(),ref.parameters()):
                self.assertEqual(opt.state[p]['step'].item(),2-i)
                if i==1:
                    self.assertTrue(torch.equal(p,q))
                    for name, value in opt.state[p].items():
                        self.assertTrue(torch.equal(value,old.state[q][name]))
                self.assertNotEqual(opt.state[p]['exp_avg'].data_ptr(),old.state[q]['exp_avg'].data_ptr())


class GateTest(unittest.TestCase):
    def test_both_pairs_and_near_tie(self):
        from verse_growth import fit_selector
        x = torch.tensor([[0]*33,[1]*33])
        gate = fit_selector(x,torch.tensor([0,1]),x)
        gate.limit = 0.
        self.assertEqual(gate(x).tolist(),[[True,True,False,False],[False,False,True,True]])
        self.assertTrue(gate(torch.full((1,33),2)).all())
