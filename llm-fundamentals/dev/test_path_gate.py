import unittest
from types import SimpleNamespace

import numpy as np
import torch

import audit243
import path_gate as gate


class GateTests(unittest.TestCase):
    def test_choices(self):
        vals = np.random.default_rng(6).normal(size=(3, 500, 4))
        vals[0, :20] = -np.inf
        limits = gate.thresholds(vals)
        where = gate.masks(vals, limits)
        self.assertEqual(where['Peak'].sum(), 4*48)
        self.assertTrue(np.array_equal(where['Peak'].sum(1), where['Rotate'].sum(1)))
        self.assertTrue(np.all(where['Peak5'] <= where['Peak']))
        self.assertTrue(np.all(where['Peak'] <= where['Peak25']))
        for k, v in where.items():
            self.assertFalse(v[:20].any(), k)
        for a, (i, p) in gate.GATES.items():
            self.assertFalse(any(audit243.threshold_errors(vals[i, 20:], p, limits[a])))

    def test_normalizer(self):
        bank = SimpleNamespace(z=torch.tensor([[0., 0., 0., 1000.]]*4),
                               l=torch.tensor([[2, 1, 0, -1]]*4))
        base = torch.zeros(1, 256)
        actual = gate.features(bank, base)
        np.testing.assert_allclose(actual[:, 0, 0], [-np.log(7), 6./7, np.log(256)])
        # Archive uses -inf for every padded logit.
        bank.z[:, -1] = -torch.inf
        np.testing.assert_allclose(actual, audit243.features(
            bank.z.numpy(), bank.l.numpy(), base.numpy()), atol=1e-9)

    def test_targets(self):
        for i in range(288):
            pos = gate.positions(i)
            self.assertTrue(np.array_equal(pos//16, np.arange(len(pos))))
            self.assertTrue(pos.max()<8191)
            self.assertGreaterEqual(len(pos), 511)

    def test_fidelity(self):
        a = np.eye(8)*5
        ref = np.roll(a, 3, axis=1)
        x = audit243.measures(a, ref, np.arange(8))
        self.assertTrue((x[:, 0]<.1).all())
        self.assertTrue((x[:, 1]>.5).all())
        self.assertTrue((x[:, 2]==0).all())
        self.assertTrue((audit243.measures(a, a, np.arange(8))[:, 1]<1e-10).all())


if __name__=='__main__':
    unittest.main()
