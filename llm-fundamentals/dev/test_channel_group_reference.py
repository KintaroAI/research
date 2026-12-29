"""F169 CPU checks of both schedules, gradients and deliberate wiring faults."""
import unittest

import torch

import channel_group_reference as reference
from channel_groups import Reader


class GroupReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(169)
        self.x = torch.randint(256, (1, 16))

    def test_shared_start_and_wrong_control(self):
        readers = []
        for arm in ('Cycle256', 'Layer256'):
            torch.random.default_generator.manual_seed(1461)
            readers.append(Reader(arm, 512))
        a, b = readers
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            shift = float((a.double()(self.x)-b.double()(self.x)).abs().max())
        self.assertGreater(shift, .001)
        for model in readers:
            before = torch.random.get_rng_state()
            result = reference.check(model.float(), self.x)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual(result['reach'], 4)
            self.assertEqual(result['params'], 6431744)
            self.assertLess(result['error'], 1e-7)
            self.assertAlmostEqual(result['wrong'], shift, places=9)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)

    def test_full_forward_and_gradients(self):
        x = self.x.reshape(2, 8)
        for arm in ('Cycle256', 'Layer256'):
            with self.subTest(arm=arm):
                model = Reader(arm, 512).double()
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

    def test_faults_after_full_reach(self):
        for arm in ('Cycle256', 'Layer256'):
            with self.subTest(arm=arm):
                model = Reader(arm, 512)
                model.layers[-1].down.stages[0].bit ^= 1
                with self.assertRaises(AssertionError):
                    reference.check(model, self.x)
                self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))

    def test_swapped_heads_and_missing_normalization(self):
        def swap(module, args, z):
            return z.unflatten(-1, (-1, 2, 192)).flip(-2).flatten(-3)

        model = Reader('Layer256', 512)
        with model.layers[0].qkv.stages[0].register_forward_hook(swap):
            with self.assertRaises(AssertionError):
                reference.check(model, self.x)
        model.layers[0].qkv._forward_hooks.clear()
        self.assertGreater(reference.check(model, self.x)['error'], .001)


if __name__ == '__main__':
    unittest.main()
