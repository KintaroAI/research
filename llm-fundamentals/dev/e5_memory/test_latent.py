import unittest

import numpy as np
import torch

from .latent_fit import Predictor, center, encode, objective
from .latent_gate import known
from .routing import Merger


class TestLatent(unittest.TestCase):
    def test_withheld(self):
        torch.manual_seed(625)
        x = torch.eye(24,768)
        head = Predictor(center(x.numpy()))
        m = Merger("C")
        ids = torch.arange(24).view(4,6)
        y = encode(m,head,x,ids)[0]
        hidden = x.clone()
        hidden[ids[:,4:]] = float("nan")
        self.assertTrue(torch.equal(y,encode(m,head,hidden,ids)[0]))
        self.assertEqual(y.shape,(4,4,768))
        self.assertTrue(torch.allclose(y.norm(dim=-1),torch.ones(4,4)))
        self.assertGreater(known(x.numpy(),ids.numpy(),head.center.numpy()),.5)
        with self.assertRaises(ValueError):
            known(x.numpy(),np.zeros((1,6),np.int64),head.center.numpy())

    def test_role_targets(self):
        x = torch.eye(12,768,requires_grad=True)
        ids = torch.arange(12).view(2,6)
        head = Predictor(torch.zeros(768))
        for arm,col in [("J",[4]*4),("S",[5]*4),("R",list(range(4)))]:
            y = x[ids[:,col]].detach().requires_grad_(True)
            cost = objective(arm,head,y,x,ids)
            self.assertEqual(cost.item(),0.)
            cost.backward()
            self.assertIsNone(x.grad)
            self.assertIsNotNone(y.grad)
            self.assertGreater(objective(arm,head,-y,x,ids).item(),1.9)
