"""The corrected audit must retain native precision checks and detect changed labels."""
import torch
import unittest

from story_precise import readouts


class TestReadouts(unittest.TestCase):
    def test_extremes(self):
        x = torch.randn((2,8192,256),generator=torch.Generator().manual_seed(157))
        y = torch.arange(16384).reshape(2,-1)%256
        x.scatter_(-1,y[...,None],13.)
        x = x.bfloat16()
        ce,errors = readouts(x,y)
        self.assertEqual(ce.dtype,torch.float64)
        self.assertTrue(torch.all(ce<.01))
        self.assertTrue(torch.all(readouts(x,(y+1)%256)[0]>5))
        self.assertLess(float(errors[0]),1e-12)

    def test_invalid(self):
        with self.assertRaises(AssertionError):
            readouts(torch.full((2,128,256),float('nan')),torch.zeros(2,128,dtype=torch.long))


if __name__ == '__main__':
    unittest.main()
