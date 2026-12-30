import unittest

import numpy as np
import torch
import mentor_teacher as task
import align_probe as gate


class Test(unittest.TestCase):
    def test_layout(self):task.controls()
    def test_thresholds(self):gate.controls()

    def test_orderless_teacher(self):
        rng=np.random.default_rng(3371)
        t=task.Teacher(dict(idf=rng.random(32),table=rng.normal(size=(32,128)),
                            linear=rng.normal(size=(512,128))),'cpu')
        x=torch.arange(32).reshape(-1,16)
        torch.testing.assert_close(t(x),t(x.flip(1)),atol=2e-6,rtol=2e-6)
        self.assertFalse(t(x).requires_grad)
        self.assertFalse(torch.equal(*t(x).unbind(0)))
        self.assertRaises(AssertionError,task.pair,t(x),'invalid')


if __name__=='__main__':unittest.main()
