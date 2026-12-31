import unittest
import torch
from recsa_permit import examples,gate


class TestPermit(unittest.TestCase):
    def test_thresholds(self):
        examples()

    def test_no_words(self):
        a = torch.tensor([[.1,.6,.3],[.3,.5,.2]],dtype=torch.double)
        f = torch.tensor([True,True,False])
        w = torch.tensor([.3,.7],dtype=torch.double)
        x,c = gate.explain(a,a.flip(0),w,f)
        y,d = gate.explain(a[:,[1,0,2]],a.flip(0)[:,[1,0,2]],w,f)
        torch.testing.assert_close(x,y)
        torch.testing.assert_close(c,d[:,[1,0,2]])
        self.assertEqual(x.size(1),16)

    def test_interpolation(self):
        w = torch.tensor([.01,.8])
        torch.testing.assert_close(gate.variants(w,torch.tensor([1.,0.])),torch.tensor([.01,gate.LIMIT],dtype=w.dtype))


if __name__=='__main__':
    unittest.main()
