"""Grouped discrete channel invariants on CPU."""
import unittest

import numpy as np
import torch

from subword_bits import Discrete
from subword_codec import unit
from subword_model import FIRST
from subword_rate import Grouped, deserialize, serialize


class TestRate(unittest.TestCase):
    def test_layout(self):
        for g in (1,2,4):
            x = np.random.default_rng(99).integers(4096,size=(2048,2,g))
            raw = serialize(x)
            self.assertEqual(raw.shape,(2048,3*g))
            np.testing.assert_array_equal(deserialize(raw,'cpu').numpy(),x)
            for j in range(g):
                p = raw[:,3*j:3*j+3].astype('i8') @ [1,256,65536]
                np.testing.assert_array_equal(p,x[:,0,j]+4096*x[:,1,j])

    def test_categorical(self):
        for g in (1,2,4):
            m = Grouped(g)
            h = unit(torch.randn(12,2,256)).requires_grad_()
            ids,q,aux = m.quantize(h)
            self.assertTrue(torch.equal(q,m.values(ids)))
            torch.testing.assert_close(q.norm(dim=-1),torch.ones(12,2))
            (q[...,0].mean()+aux).backward()
            self.assertGreater(h.grad.norm().item(),0)
            table = m.base.table.weight.grad[FIRST:]
            self.assertGreater(table.view(-1,g,256//g).abs().sum((0,2)).min().item(),0)

    def test_same_single(self):
        m = Discrete('Spread')
        r = Grouped(1)
        r.load_state_dict(m.state_dict())
        x = torch.arange(32).view(-1,8)
        self.assertTrue(torch.equal(m(x)[0],r(x)[0]))
        self.assertTrue(torch.equal(m.encode(x),r.encode(x)[...,0]))


if __name__=='__main__':
    unittest.main()
