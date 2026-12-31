import unittest
import torch
import recsa_address as run


class CheckAddress(unittest.TestCase):
    def test_reference(self):
        run.synthetic()

    def test_limits(self):
        run.limits()

    def test_derivative(self):
        g = torch.Generator().manual_seed(461)
        q = torch.randn(1,64,generator=g,requires_grad=True)
        keys = [torch.randn(m,64,generator=g,requires_grad=True) for m in (4096,512,64)]
        rot = torch.randn(2,64,32,generator=g)
        c = run.aux.path(q,keys,rot,torch.tensor(2032),torch.tensor(153))
        c.mean().backward()
        self.assertGreater(float(q.grad.norm()),0)
        for j,k in enumerate(keys):
            self.assertGreater(float(k.grad[153//8**j].norm()),0)
            self.assertEqual(float(k.grad[2032//8**j+1:].norm()),0)


if __name__=='__main__':
    unittest.main()
