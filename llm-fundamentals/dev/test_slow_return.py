import unittest
import torch
import slow_return as sr


class Rate(unittest.TestCase):
    def test_slow_schedule(self):
        model=torch.nn.Linear(2,1)
        opt=sr.slow_optimizer(model)
        for i in range(1,66):
            opt.param_groups[0]['lr']=.001*min(1,i/64)
            opt.zero_grad(set_to_none=True)
            model(torch.ones(3,2)).sum().backward()
            opt.step()
            self.assertAlmostEqual(opt.param_groups[0]['lr'],.0001*min(1,i/64))

    def test_compare(self):
        a=[dict(t=torch.zeros(3))]
        sr.compare(a,a)
        with self.assertRaises(AssertionError):
            sr.compare(a,[dict(t=torch.ones(3))])
