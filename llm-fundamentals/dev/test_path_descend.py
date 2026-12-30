import unittest

import numpy as np
import torch

import audit236
import path_descend as m


class DescendantTests(unittest.TestCase):
    def test_selection(self):
        torch.set_num_threads(1)
        data = torch.randn(1, 8192, 4, 3, 64, generator=torch.Generator().manual_seed(253))
        pos = (4096, 7999)
        store = m.coarse.Bank(data, [0, 0], pos)
        for f in m.FACTORS:
            store.start(f)
            for a in m.ARMS:
                y, x, l, work = m.expand(store, a)
                self.assertTrue(work>0)
                delta = (l>=0).sum(1)-(store.l>=0).sum(1)
                self.assertTrue((delta<=128).all())
                if a!='Wave':
                    self.assertTrue((delta==128).all())
                for j, q in enumerate(pos):
                    r = slice(j*4, j*4+4)
                    ref = audit236.direct(data[0].numpy(), q, x[r].numpy(), l[r].numpy())
                    np.testing.assert_allclose(y[j].numpy(), ref, atol=1e-6)

    def test_leaf_shortage(self):
        torch.set_num_threads(1)
        data = torch.zeros(1, 8192, 4, 3, 64)
        data[:, :, :, 2] = 1.
        store = m.coarse.Bank(data, [0], [4096])
        store.start(8)
        y, _, l, _ = m.expand(store, 'Wave')
        self.assertTrue(torch.allclose(y, torch.ones_like(y), atol=2e-6))
        self.assertTrue(int((l>=0).sum())>int((store.l>=0).sum()))

    def test_bad_arm(self):
        with self.assertRaises(ValueError):
            m.expand(None, 'missing')


if __name__=='__main__':
    unittest.main()
