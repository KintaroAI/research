"""F165. Check the packed reader against independent CPU double arithmetic."""
import unittest

import torch

from channel_model import Reader
import channel_reference as reference


ARMS = ('Dense', 'Butterfly', 'Cycle', 'Fixed')


class ChannelReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(165)
        self.x = torch.randint(256, (1, 16))

    def test_controls_and_reach(self):
        # Eight labels exercise a Cycle bit change between layers.
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = Reader(arm, 512, depth=2)
                before = torch.random.get_rng_state()
                result = reference.check(model, self.x)
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
                self.assertLess(result['error'], 1e-7)
                self.assertGreater(result['plain'], .001)
                self.assertGreater(result['miswire'], .001)
                self.assertEqual(result['reach'], 2 if arm == 'Fixed' else 8)
                self.assertEqual(result['params'], sum(p.numel() for p in model.parameters()))

    def test_logits_and_gradients(self):
        x = self.x.reshape(2, 8)
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = Reader(arm, 256, depth=2).double()
                embedded = []
                with model.embed.register_forward_hook(lambda m, args, z: embedded.append(z)):
                    actual = model(x)
                inputs = model.embed.weight[x]
                expected = reference.logits(model, x, embedded=inputs)
                torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
                probe = torch.randn_like(expected)
                have = torch.autograd.grad(actual, (embedded[0], *model.parameters()), probe)
                want = torch.autograd.grad(expected, (inputs, *model.parameters()), probe)
                self.assertGreater(float(want[0].abs().max()), 0)
                for a, b in zip(have, want, strict=True):
                    torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-8)

    def test_wrong_permutation(self):
        model = Reader('Butterfly', 256)

        def bad(module, args, value):
            return value.roll(64, dims=-1)

        # An internal permutation fails the direct probe.
        with model.layers[0].up.stages[1].register_forward_hook(bad):
            with self.assertRaises(AssertionError):
                reference.check(model, self.x)
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        # A defect outside any one stage still fails the whole reader.
        with model.layers[0].out.register_forward_hook(bad):
            corrupt = reference.check(model, self.x)
        self.assertGreater(corrupt['error'], .001)
        self.assertAlmostEqual(corrupt['error'], corrupt['miswire'], places=8)

    def test_missing_qk_normalization(self):
        model = Reader('Cycle', 256)
        for layer in model.layers:
            layer.qkv._forward_hooks.clear()
        corrupt = reference.check(model, self.x)
        self.assertGreater(corrupt['error'], .001)
        self.assertAlmostEqual(corrupt['error'], corrupt['plain'], places=8)


if __name__ == '__main__':
    unittest.main()
