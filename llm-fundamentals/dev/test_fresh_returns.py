import unittest

import numpy as np
import torch

import fresh_returns as f


class NewPassages(unittest.TestCase):
    def test_split_recovery(self):
        original=np.random.default_rng(123).integers(97,123,65537,dtype=np.uint8).tobytes()
        x,h=f.blocks(original,2913)
        y,j=f.blocks(original,2914)
        self.assertNotEqual(h,j)
        self.assertFalse(torch.equal(x,y))
        self.assertEqual(x.shape,(512,129))
        self.assertTrue(torch.equal(x[:,1:].flatten().sort().values,y[:,1:].flatten().sort().values))

    def test_swap_screen(self):
        packet=b'letters passed from one learner to the next '*3
        self.assertGreaterEqual(len(packet),128)
        prior={'example':b'prefix'+packet+b'suffix'}
        swapped=packet.translate(f.SWAP)
        self.assertFalse(f.mt.matches(swapped,prior))
        self.assertTrue(f.mt.matches(swapped,f.protect(prior)))
        self.assertTrue(f.mt.matches(packet,f.protect(prior)))
