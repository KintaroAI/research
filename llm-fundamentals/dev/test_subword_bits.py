"""All channels must have a genuinely hard forward and a useful gradient."""
import unittest

import torch
from subword_bits import Discrete, NAMES, divergence, unit
from subword_codec import pack, unpack
from subword_model import FIRST


class TestBits(unittest.TestCase):
    def test_signs(self):
        model = Discrete('Bits')
        ids = torch.arange(4096).reshape(-1,2)
        x = torch.zeros((2048,2,256))
        x[...,:12] = model.signs(ids)
        chosen,q,_ = model.quantize(unit(x))
        self.assertTrue(torch.equal(chosen,ids))
        self.assertTrue(torch.equal(q,model.values(torch.tensor(unpack(pack(ids.numpy()))))))
        self.assertTrue(torch.equal(model.signs(torch.tensor([1]))[0,:2],torch.tensor([1.,-1.])))

    def test_derivatives(self):
        for name in NAMES:
            torch.manual_seed(72)
            model = Discrete(name)
            h = unit(torch.randn(32,2,256)).requires_grad_()
            ids,q,loss = model.quantize(h)
            self.assertTrue(torch.equal(q,model.values(ids)))
            (q[...,0].mean()+loss).backward()
            self.assertGreater(h.grad.norm().item(),0)
            self.assertGreater(model.base.table.weight.grad[FIRST:].norm().item(),0)
            self.assertEqual(loss.item()>0,name=='Spread')

    def test_uniform(self):
        self.assertEqual(divergence(torch.zeros(1,2,4096)).item(),0)
        self.assertGreater(divergence(torch.eye(2)[None]).item(),.65)


if __name__=='__main__':
    unittest.main()
