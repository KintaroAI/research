"""F255 CPU tests for decomposed parent mass, branch ownership and a damaged control."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import audit255
import path_values as study


class Values(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = torch.randn(1,4096,4,3,64,generator=torch.Generator().manual_seed(255))
        bank = study.search.path.Archive(cls.z,[0,0],[3090,4001])
        cls.split = study.Split(bank)

    def test_independent_reads(self):
        self.assertFalse(any(audit255.cover(self.split)))
        outputs = self.split.outputs()
        for index,q in enumerate((3090,4001)):
            truth = audit255.direct(self.z[0].numpy(),q,self.split,index)
            for a in study.ARMS:
                np.testing.assert_allclose(outputs[a][index],truth[a],rtol=0,atol=2e-6)

    def test_no_child_values(self):
        # Poison the entire backing archive's V after constructing the original live pages.
        bank = self.split.bank
        damaged = bank.kv.clone()
        damaged[:,:,1,:] = torch.nan
        with patch.object(bank,'kv',damaged):
            result = self.split.keys()
        torch.testing.assert_close(result,self.split.collapsed(),rtol=0,atol=2e-6)

    def test_identity_and_damage(self):
        results = self.split.outputs()
        for a in ('Base','Key4'):
            torch.testing.assert_close(results[a],self.split.bank.read(a)[0])
        torch.testing.assert_close(results['ValuesOnly'],results['Base'],rtol=0,atol=2e-6)
        for a in ('Swap','KeysOnly'):
            self.assertGreater(float((results[a]-results['Key4']).abs().max()),1e-5)

    def test_thresholds(self):
        self.assertTrue(all(study.synthetic()))


if __name__=='__main__':
    unittest.main()
