"""F256 CPU checks for compressed sibling reconstruction and payload sizes."""
from collections import defaultdict
import unittest

import numpy as np
import torch

import audit256
import path_detail as study


class Detail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = torch.randn(1,8192,4,3,64,generator=torch.Generator().manual_seed(256))
        cls.q = [3090,4001,8191]
        bank = study.search.path.Archive(cls.z,[0]*len(cls.q),cls.q)
        cls.split = study.pv.Split(bank)
        cls.obs = defaultdict(list)
        cls.outputs,cls.storage,cls.decoded = study.outputs(cls.split,cls.obs)

    def test_independent_reads(self):
        for i,q in enumerate(self.q):
            for a,d in self.decoded.items():
                truth,errors = audit256.direct(self.z[0].numpy(),q,self.split,i,d,a=='Detail8')
                self.assertLess(max(errors),1e-5)
                np.testing.assert_allclose(self.outputs[a][i],truth,rtol=0,atol=2e-6)

    def test_full_coverage(self):
        actual = self.split.bank.vectors(self.split.a,self.split.l,1)
        keep = self.split.l>=0
        torch.testing.assert_close(self.decoded['Detail32'][keep],actual[keep],rtol=0,atol=2e-6)
        self.assertEqual(max(self.obs['poison']),0)
        self.assertGreater(float((self.outputs['Detail8']-self.outputs['Key4']).abs().max()),1e-6)

    def test_payload(self):
        self.assertEqual(self.storage,dict(children=16515072,details=8257536,codes=2064384,scales=129024))

    def test_recursion(self):
        # A changed first detail must propagate even through a deeper, exact detail.
        inputs = (torch.tensor([[[10.]]]),torch.tensor([[0]]),torch.tensor([[0]]),
                  torch.tensor([[2]]),torch.tensor([[2]]),torch.tensor([0,4,6]))
        codes = torch.tensor([[[1],[2],[3]]],dtype=torch.int8)
        scale = torch.full_like(codes,2.,dtype=torch.float32)
        v = study.decode(*inputs,codes,scale)
        self.assertEqual(v.flatten().tolist(),[10.,16.,0.,8.])

    def test_thresholds_and_rounding(self):
        self.assertTrue(all(study.synthetic()))


if __name__=='__main__':
    unittest.main()
