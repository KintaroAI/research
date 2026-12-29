"""CPU-only synthetic checks for F162. No checkpoint or corpus access."""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

import crossed
import landmarks as lm
from story_normalized import Reader


def explicit_indices(x, arm):
    """Sort every complete older range from scratch for the test oracle."""
    batch, t = x.shape
    blocks = t // 128
    levels = (blocks-1).bit_length()
    found = torch.full((batch, blocks, levels, 16), -1)
    if arm == 'Local':
        return found
    priority = np.random.default_rng(162).permutation(t).tolist()
    for b, row in enumerate(x.tolist()):
        scores = priority.copy()
        if arm == 'Capitals':
            for j in range(t):
                if any(65 <= c <= 90 for c in row[max(0, j-3):j+1]):
                    scores[j] += t
        for i in range(blocks):
            for level in range(levels):
                size = 2**level
                positions = range(max(0, i-2*size)*128, (i-size)*128)
                chosen = sorted(positions, key=scores.__getitem__, reverse=True)[:16]
                if chosen:
                    found[b, i, level] = torch.tensor(chosen)
    return found


def explicit_mask(x, arm):
    """Only these small synthetic checks use a full quadratic mask."""
    b, t = x.shape
    query = torch.arange(t)[:, None]
    keys = torch.arange(t)
    if arm == 'Full':
        return (keys <= query).expand(b, -1, -1)
    mask = ((keys <= query) & (keys//128 >= query//128-1)).repeat(b, 1, 1)
    for row, selected in enumerate(explicit_indices(x, arm)):
        for i, levels in enumerate(selected):
            mask[row, 128*i:128*(i+1), levels[levels >= 0]] = True
    return mask


def explicit_logits(model, x, arm):
    mask = explicit_mask(x, arm)
    z = model.embed(x) + crossed.sinusoid(model.width, x.device)[:x.shape[1]]
    for layer in model.layers:
        projected = layer.qkv(layer.norm1(z)).view(*x.shape, 4, 3, 64)
        q, k, v = projected.transpose(1, 2).unbind(3)
        dots = q @ k.transpose(-2, -1) / 8
        p = dots.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        z = z + layer.out((p @ v).transpose(1, 2).flatten(2))
        z = z + layer.down(F.gelu(layer.up(layer.norm2(z)), approximate='tanh'))
    return F.linear(model.norm(z), model.embed.weight)


class SelectionTest(unittest.TestCase):
    def test_all_ranges(self):
        g = torch.Generator().manual_seed(862)
        for blocks in (1, 2, 3, 4, 5, 9, 16, 17, 33):
            x = torch.randint(0, 256, (2, blocks*128), generator=g, dtype=torch.uint8)
            for arm in ('Random', 'Capitals', 'Local'):
                with self.subTest(blocks=blocks, arm=arm):
                    torch.testing.assert_close(lm.select(x, arm), explicit_indices(x, arm))

    def test_capital_and_next_three_across_boundary(self):
        x = torch.full((3, 640), ord('a'))
        x[0, 127:131] = torch.tensor(list(b'A.!?'))
        x[1, 127:131] = torch.tensor(list(b'Zxyz'))
        x[2, 127:131] = torch.tensor(list(b'@[z!'))
        selected = lm.select(x, 'Capitals')
        self.assertTrue(torch.equal(selected[0], selected[1]))
        self.assertEqual(selected[0, 2, 0, 0].item(), 127)
        self.assertEqual(set(selected[0, 3, 0, :3].tolist()), {128,129,130})
        random = lm.select(x, 'Random')
        self.assertTrue(torch.equal(selected[2], random[0]))
        self.assertFalse(torch.equal(selected[0], random[0]))
        self.assertTrue(torch.equal(lm.select(x.fill_(65), 'Capitals'), random))

    def test_bad_arguments(self):
        for length in (0, 127, 129, 2047):
            with self.assertRaises(ValueError):
                lm.select(torch.zeros(1, length), 'Local')
        with self.assertRaises(ValueError):
            lm.select(torch.zeros(1, 128), 'Other')


class AttentionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(162)
            cls.model = Reader('Dense').double().eval()
            cls.x = torch.randint(0, 256, (2, 768))

    @torch.inference_mode()
    def test_against_explicit_softmax(self):
        original = self.model(self.x)
        for arm in lm.ARMS:
            with self.subTest(arm=arm):
                got = lm.forward(self.model, self.x, arm)
                expected = explicit_logits(self.model, self.x, arm)
                torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-11)
                if arm == 'Full':
                    self.assertTrue(torch.equal(got, original))
                else:
                    # No attention mass on absent keys in the first two blocks.
                    torch.testing.assert_close(got[:, :256], original[:, :256],
                                               atol=1e-11, rtol=1e-11)
                    self.assertGreater((got[:, 256:]-original[:, 256:]).abs().max(), 1e-4)
        self.assertTrue(torch.equal(self.model(self.x), original))

    def test_suffix_cannot_change_prefix(self):
        x = self.x[:1].byte()
        expected = lm.forward(self.model, x, 'Capitals')
        for cut in (127, 128, 255, 256, 513, 767):
            changed = x.clone()
            changed[:, cut:] = 90
            actual = lm.forward(self.model, changed, 'Capitals')
            torch.testing.assert_close(actual[:, :cut], expected[:, :cut], rtol=0, atol=0)

    def test_four_layer_local_limit(self):
        pair = self.x[:1].repeat(2, 1)
        pair[1, :4] = torch.tensor(list(b'Anna'))
        logits = lm.forward(self.model, pair, 'Local')
        self.assertFalse(torch.equal(logits[0, :4], logits[1, :4]))
        self.assertTrue(torch.equal(logits[0, 640:], logits[1, 640:]))

    def test_detect_wrong_reader(self):
        with self.assertRaises(ValueError):
            lm.forward(crossed.Reader('Dense'), self.x, 'Full')
        with self.assertRaises(ValueError):
            lm.forward(Reader('Tree'), self.x, 'Full')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
