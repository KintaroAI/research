import unittest
import torch
import numpy as np

import recsa_absolute as gate


class Absolute(unittest.TestCase):
    def test_signals(self):
        gate.controls()
        x = np.array([[.25,.2],[.65,.6]])
        np.testing.assert_allclose(*gate.weights(x))

    def test_initial(self):
        z = torch.randn(11,18,dtype=torch.double)
        torch.testing.assert_close(gate.initial(18)(z),gate.initial(16)(z[:,:16]))

    def test_objective(self):
        z = torch.tensor([2.,-2.,-2.],requires_grad=True,dtype=torch.double)
        y = torch.ones(3,2,dtype=torch.double)
        self.assertAlmostEqual(float(gate.objective(z,y,False)[1].detach()),0.)
        loss = gate.objective(z,y,True)[1]
        loss.backward()
        self.assertTrue(z.grad[0]<0 and z.grad[1]>0 and z.grad[2]>0)


if __name__=='__main__':
    unittest.main()
