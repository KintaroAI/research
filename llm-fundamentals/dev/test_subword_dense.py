"""Small CPU invariants for the tied reader and schedule."""
import unittest

import numpy as np
import torch

from subword_model import Reader, WORDS
from subword_dense import batches, objective, schedule


class ReaderTest(unittest.TestCase):
    def test_shift_and_rate(self):
        data = torch.arange(1024*4+4)
        x = batches(data)
        self.assertTrue(torch.equal(x[:,1:].flatten(),data[1:4097]))
        order, lr = schedule(1200*8192+1025)
        self.assertEqual(order.shape,(1200,8))
        self.assertEqual(len(np.unique(order)),9600)
        np.testing.assert_allclose(lr[[0,999,-1]],[5e-7,5e-4,5e-5])

    def test_heads(self):
        torch.manual_seed(7)
        m = Reader(128, 2)
        x = torch.randint(WORDS,(3,16))
        pred = m(x)
        self.assertEqual(pred.shape, (3,16,WORDS))
        edited = x.clone()
        edited[:,7:] = 1
        torch.testing.assert_close(m(edited)[:,:7],pred[:,:7])
        idx = (torch.arange(3), torch.tensor([0,4,9]))
        torch.testing.assert_close(m(x,select=idx),pred[idx])
        objective(m,x)[0].backward()
        grad = m.table.weight.grad
        self.assertEqual(grad[WORDS:].count_nonzero().item(),0)
        self.assertTrue((grad[:WORDS].abs().sum(-1)>0).all())


if __name__ == '__main__':
    unittest.main()
