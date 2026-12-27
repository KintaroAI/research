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


class WritingTest(unittest.TestCase):
    def test_free_to_stay_or_change(self):
        from verse_write import produce

        class Constant(torch.nn.Module):
            def __init__(self, letter):
                super().__init__()
                self.letter = letter

            def forward(self,x):
                result = torch.zeros(*x.shape,65)
                result[:,:,self.letter] = 9
                return result

        nets = [Constant(0),Constant(1)]
        x = torch.zeros((2,128),dtype=torch.long)
        truth = torch.ones_like(x)
        truth[0] = 0
        draw = torch.rand((2,40))
        args = (nets,x,draw)
        once = produce(*args,0,actual=truth)
        self.assertFalse(once['routes'].any())
        every = produce(*args,1,actual=truth)
        self.assertFalse(every['routes'][0].any())
        self.assertFalse(every['routes'][1,:16].any())
        self.assertTrue(every['routes'][1,17:].all())
        chunk = produce(*args,16,actual=truth)
        self.assertFalse(chunk['routes'][1,:32].any())
        self.assertTrue(chunk['routes'][1,32:].all())
        mixed = produce(*args,1,actual=truth,mix=True)
        self.assertTrue((mixed['probs'][:,:,:2]>.45).all())
        alone = produce(nets[:1],x,draw*0,0)
        self.assertFalse(alone['ids'].any())

    def test_future_characters_hidden(self):
        from verse_write import produce
        torch.manual_seed(67)
        nets = [Writer(32),Writer(32)]
        x = torch.randint(65,(4,128))
        draw = torch.rand((4,10))
        y = torch.randint(65,(4,10))
        a = produce(nets,x,draw,1,actual=y)
        y[:,5:] = 0
        b = produce(nets,x,draw,1,actual=y)
        for key in ('cost','routes','probs'):
            self.assertTrue((a[key][:,:6]==b[key][:,:6]).all())
