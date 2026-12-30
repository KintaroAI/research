import unittest
import torch

import align_objectives as task
import align_probe as probe


class Align(unittest.TestCase):
    def test_contrast(self):task.controls()
    def test_boundaries(self):probe.controls()

    def test_permutation(self):
        rng=torch.Generator().manual_seed(3321)
        x=torch.randn(64,2,128,generator=rng)
        torch.testing.assert_close(task.contrast(x,False),task.contrast(x.flip(1),False))
        shuffle=torch.randperm(64,generator=rng)
        torch.testing.assert_close(task.contrast(x,False),task.contrast(x[shuffle],False))

    def test_mixed(self):
        for k in task.ARMS:
            r,m,p=(torch.ones((),requires_grad=True) for _ in range(3))
            task.combine(r,m,p,k).backward()
            self.assertEqual(float(r.grad),1.)
            self.assertAlmostEqual(float(m.grad),.1)
            self.assertEqual(float(p.grad),float(k=='Mixed'))


if __name__=='__main__':unittest.main()
