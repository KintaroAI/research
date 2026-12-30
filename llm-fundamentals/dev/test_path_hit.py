import unittest

import numpy as np
import torch

import audit236
import audit251
import path_hit as h


class Intervention(unittest.TestCase):
    def test_boundaries(self):
        self.assertTrue(all(h.synthetic()))
        a = torch.tensor([[0,4,6,8,10,12]])
        depth = torch.tensor([[2,1,1,1,1,1]])
        seen = h.classify(a,depth,7,3)
        self.assertEqual(seen['Hit'].int().tolist(),[[0,0,1,1,0,0]])
        self.assertEqual(seen['Before'].int().tolist(),[[0,1,1,0,0,0]])
        self.assertEqual(seen['BeforeOnly'].int().tolist(),[[0,1,0,0,0,0]])

    def test_reads(self):
        z = torch.randn(1,2048,4,3,64,generator=torch.Generator().manual_seed(251))
        bank = h.search.path.Archive(z,[0],[1777])
        a = bank.descend('Key4')[0][0,-1].item()
        paths = h.Choices(bank,[(max(5,a),3)])
        self.assertFalse(any(audit251.intervals(paths)))
        for arm in h.ARMS:
            y,starts,levels = paths.read(arm)
            exact = audit236.direct(z[0].numpy(),1777,starts.numpy(),levels.numpy())
            np.testing.assert_allclose(y[0],exact,rtol=0,atol=2e-6)
            if arm in h.ENDPOINTS:
                torch.testing.assert_close(y,bank.read(arm)[0],rtol=0,atol=2e-6)

    def test_selection(self):
        rows = [dict(gap=g) for g in [800,1024]*12]
        self.assertEqual(h.selected(rows),list(range(16)))

    def test_conditional_counts(self):
        f = np.array([[0,1],[0,1]])
        t = np.array([[1,0],[0,1]])
        raw = dict(Base=np.array([t,f,f,f,f]),Key4=np.array([t,t,t,t,t]),
                   Hit=np.array([t,t,f,t,f]),Miss=np.array([t,f,t,t,f]))
        control = dict(gain=.15,ci=[.01,.2])
        records = dict(Hit=dict(vs=dict(Miss=control,BeforeOnly=control)))
        result = h.mechanism(raw,records)
        self.assertEqual(result['n'],4)
        for k in ('unique','either','joint','miss_only'):
            self.assertEqual(result[k],1)
        self.assertFalse(result['passed'])


if __name__=='__main__':
    unittest.main()
