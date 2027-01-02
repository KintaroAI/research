import unittest
import torch

from .prefix_model import Prefix, objective, order, scales
from .test_read import fixtures


class States(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(order([0,2]).tolist(),[0,2,1,3,8,10,9,11])

    def test_paired(self):
        target = torch.arange(8*3*4,dtype=torch.float32).view(8,3,4)
        scale = scales(target)
        flipped = target.view(4,2,3,4).flip(1).view_as(target)
        self.assertEqual(objective(target,target,scale)[2].item(),0)
        self.assertEqual(objective(target,flipped,scale)[2].item(),4)
        self.assertEqual(objective((target+flipped)/2,target,scale)[2].item(),1)
        self.assertEqual(objective(target,target,scale,True)[2].item(),
                         objective(target,flipped,scale,True)[2].item())

    def test_no_partner(self):
        model = Prefix()
        x = torch.randn(4,768)
        out = model(x)
        torch.testing.assert_close(out.square().mean(-1),torch.ones(4,4))
        x[1] *= -1
        torch.testing.assert_close(out[0],model(x)[0],atol=0,rtol=0)

    def test_panel(self):
        self.assertEqual(fixtures(),4)
