import unittest

import numpy as np
import torch

import path_fidelity as study


class Tests(unittest.TestCase):
    def test_probabilities(self):
        a = torch.randn((9,256),generator=torch.Generator().manual_seed(239))*15.
        b = a.flip(1)
        actual = study.js(a,b).numpy()
        ref = study.audit239.js(a.numpy(),b.numpy())
        np.testing.assert_allclose(actual,ref,atol=1e-12,rtol=0)
        self.assertTrue((study.js(a,a).abs()<1e-12).all())

    def test_mask(self):
        ids = torch.zeros(1,2,2,256,dtype=torch.uint8)
        ids[:,:,1,128:] = 56
        x,q = study.prefixes(([dict(target=128)],ids))
        self.assertTrue((q==127).all() and not x.any())
        ids[:,:,1,127] = 42
        self.assertRaises(AssertionError,study.prefixes,([dict(target=128)],ids))

    @torch.inference_mode()
    def test_shift(self):
        z = torch.randn(1,4096,4,3,64,generator=torch.Generator().manual_seed(239))
        bank = study.search.path.Archive(z,[0],[3735])
        y,a,l = study.shifted4(bank)
        _,_,other = bank.read('Key4')
        self.assertTrue(torch.equal((l>=0).sum(1),(other>=0).sum(1)))
        verify = study.audit236.direct(z[0].numpy(),3735,a.numpy(),l.numpy())
        np.testing.assert_allclose(verify,y[0],atol=1e-6,rtol=0)

    def test_gate(self):
        values = {}
        for name,m in [('Base',.10),('Shift4',.10),('Key4',.07),('Key32',.13),('Shift',.10)]:
            values[name] = dict(js=[m]*192,agree=[1]*192,live=[4]*192,sq=[m]*192,norm=[1]*192)
        self.assertTrue(study.analyze(values)['passed'])
        values['Key4']['js'] = [.081]*192
        self.assertFalse(study.analyze(values)['passed'])


if __name__=='__main__':
    unittest.main()
