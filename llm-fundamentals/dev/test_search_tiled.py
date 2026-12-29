"""Small real tile tests for gradients, boundaries and replay compatibility."""
import unittest

import torch
import torch.nn.functional as F

from attention_tiles import tiled
import search_reader


class TileTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(180)

    def test_gradients_all_open(self):
        z = torch.randn(384, 1, 3, 8, dtype=torch.double, requires_grad=True)
        q,k,v = z.transpose(0,1).unbind(2)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)[0]
        dy = torch.randn_like(y)
        want = torch.autograd.grad(y,z,dy)[0]
        for tile in (8,32,128):
            a = tiled(z,tile)
            torch.testing.assert_close(a,y)
            torch.testing.assert_close(torch.autograd.grad(a,z,dy)[0],want)

    def test_anchors(self):
        z = torch.randn(1024, 1, 3, 64)
        for recent in (False, True):
            expected = search_reader.sparse(z,'Recent+' if recent else 'Mean+')
            actual = tiled(z, recent=recent)
            torch.testing.assert_close(actual[::32],expected[::32])
            if recent:
                torch.testing.assert_close(actual,expected)

    def test_old_gradients_and_masks(self):
        z = torch.randn(1024, 1, 3, 8, requires_grad=True)
        for parts in (1,8):
            a = tiled(z, parts=parts)
            delta = torch.autograd.grad(a[947].sum(),z)[0]
            self.assertGreater(float(delta[:512,:,2].abs().min()),0)
            self.assertEqual(float(delta[948:].abs().max()),0)

    def test_invalid(self):
        for n,tile in ((100,32),(256,40)):
            with self.assertRaises(ValueError):
                tiled(torch.zeros(n,4,3,64),tile=tile)


if __name__ == '__main__':
    unittest.main()
