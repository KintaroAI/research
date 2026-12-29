"""F201. Precision, thresholds and state equality."""
import unittest
from types import SimpleNamespace
import torch
import branch_pilot as p


class Pilot(unittest.TestCase):
    def test_bits(self):
        z=torch.zeros(2,128,256)
        y=torch.arange(256).view(2,128)
        a,b=p.measure(z,y)
        self.assertEqual(int(b.sum()),1)
        torch.testing.assert_close(a,torch.full_like(a,8))
        z.scatter_(-1,y[...,None],80)
        a,b=p.measure(z,y)
        self.assertEqual(int(b.sum()),256)
        self.assertLess(float(a.max()),1e-14)

    def test_limits(self):
        rows=p.verdict(dict(Dense=dict(bpb=1.,seconds=100.),
            A=dict(bpb=1.15,seconds=80.),B=dict(bpb=1.151,seconds=81.)),2.)
        self.assertTrue(rows['A']['learned'] and rows['A']['fast'])
        self.assertFalse(rows['B']['learned'] or rows['B']['fast'])

    def test_detect_mutation(self):
        def state():
            m=torch.nn.Linear(1,1,bias=False)
            m.weight.data.fill_(1)
            opt=torch.optim.AdamW(m.parameters())
            opt.state[m.weight]['step']=torch.tensor(0)
            return SimpleNamespace(model=m,opt=opt)
        x,y=state(),state()
        self.assertTrue(p.same_buffers(x,y))
        y.opt.state[y.model.weight]['step']+=1
        self.assertFalse(p.same_buffers(x,y))


if __name__=='__main__':
    unittest.main()
