"""F177 unit tests with raw data independent of F157."""
import unittest

import numpy as np
import torch

import search_groups as study


class GroupTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(177)
        self.z = torch.randn(1024, 4, 3, 64)

    def test_control(self):
        close, far = study.known('cpu')
        self.assertLess(close, 1e-4)
        self.assertGreater(far, 1e-3)

    def test_centers(self):
        anchors = torch.eye(64)[:8].unsqueeze(0)
        x = torch.randn(2, 1024, 64)
        got = study.fit(x)
        self.assertTrue(torch.equal(got, study.fit(x)))
        ids = study.nearest(x[:1], anchors)
        np.testing.assert_array_equal(ids.numpy(), x[:1, :, :8].argmax(-1).numpy())

    def test_fp64(self):
        z = self.z
        c = torch.randn(4, 8, 64)
        for m in study.METHODS:
            for recent in (False, True):
                plan = m+('Recent' if recent else '')
                y = study.second(z, plan, c, 128)
                for i in (0, 256, 512, 973):
                    a, _ = study.oracle.read(z.numpy(), i, 1, m, c.numpy(), recent)
                    np.testing.assert_allclose(y[i, 64:128].numpy(), a, atol=1e-5)

    def test_prefix(self):
        z = self.z
        c = torch.randn(4, 8, 64)
        for m in study.METHODS:
            a = study.second(z, m, c)
            b = study.second(z[:768], m, c)
            torch.testing.assert_close(a[:768], b)


if __name__ == '__main__':
    unittest.main()
