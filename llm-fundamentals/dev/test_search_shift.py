import unittest
import torch
from torch import nn
import search_shift as s


class Shift(unittest.TestCase):
    def test_direction(self):
        x=torch.randn(4,12,8)
        for delay in (1,2):
            y=s.shift(x,delay)
            self.assertTrue(torch.equal(y[:,:delay],x[:,:delay]))
            self.assertTrue(torch.equal(y[:,delay:],x[:,delay:]+.5*x[:,:-delay]))
            self.assertTrue(torch.equal(y[0],s.shift(x[0],delay)))
            self.assertTrue(torch.equal(x[:,:1],s.shift(x[:,:1],delay)))

    def test_no_wrap(self):
        x=torch.randn(2,11,8,requires_grad=True)
        y=s.shift(x,1)
        y[0,4].sum().backward()
        self.assertTrue(torch.all(x.grad[0,3]==.5))
        self.assertTrue(torch.all(x.grad[0,4]==1))
        self.assertEqual(x.grad.sum().item(),12.)

    def test_input_only(self):
        m=nn.Module()
        m.embed=nn.Embedding(10,4)
        w=m.embed.weight.detach().clone()
        s.attach(m,1)
        self.assertTrue(torch.equal(m.embed.weight,w))
        self.assertTrue(torch.equal(m.embed(torch.arange(10)),s.shift(w,1)))
        with self.assertRaises(ValueError):
            s.attach(m,2)

    def test_cleanup(self):
        original=s.audit.frozen
        with self.assertRaises(ArithmeticError):
            with s.shifted(1):
                self.assertIsNot(original,s.audit.frozen)
                raise ArithmeticError
        self.assertIs(original,s.audit.frozen)


if __name__=='__main__':
    unittest.main()
