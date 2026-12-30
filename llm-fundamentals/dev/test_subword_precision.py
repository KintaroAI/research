"""The byte format, including all possible normalized FP16 component values."""
import unittest

import numpy as np
import torch

from audit266 import pack_reference,passes
from subword_precision import CLIP,pack,unpack,check_inverse


class ScalarTest(unittest.TestCase):
    def test_pack(self):
        f = np.arange(65536,dtype='<u2').view('<f2').astype('f4')
        f[~np.isfinite(f)|(abs(f)>1)] = 0
        x = f.reshape(-1,2,256)
        for b in CLIP:
            raw = pack(torch.tensor(x),b)
            np.testing.assert_array_equal(raw,pack_reference(x,b))
            self.assertEqual(raw.shape,(128,b*64))
            y = unpack(raw,b,'cpu')
            check_inverse(raw,b,y)
            with self.assertRaises(AssertionError):
                check_inverse(raw,b,y.roll(1,dims=-1))
            torch.testing.assert_close(y.norm(dim=-1),torch.ones(128,2),rtol=0,atol=.001)

    def test_damaged(self):
        x = torch.zeros(4,2,256)
        for bad in (torch.nan,torch.inf,-torch.inf):
            x[1,0,91] = bad
            for bits in (16,*CLIP):
                with self.assertRaises(ValueError):
                    pack(x,bits)

    def test_high(self):
        x = torch.randn(31,2,256).half().float()
        self.assertTrue(torch.equal(x,unpack(pack(x,16),16,'cpu')))

    def test_sign(self):
        x = torch.ones(8,2,256)
        x[:,:,::2] = -1
        self.assertTrue(np.all(pack(x,1)==170))
        self.assertTrue(torch.equal(x/16,unpack(pack(x,1),1,'cpu')))

    def test_decision(self):
        r = {'acc':.98}
        self.assertTrue(passes(dict(acc=.94,shuffle=.15),r))
        self.assertFalse(passes(dict(acc=.91,shuffle=.15),r))


if __name__=='__main__':
    unittest.main()
