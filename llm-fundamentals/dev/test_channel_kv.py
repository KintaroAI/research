"""F171. CPU-only random readers, including both grouped pairing schedules."""
from contextlib import ExitStack
import unittest

import torch

import channel_budget
import channel_groups
import channel_model
from channel_kv import Cache


def readers():
    for arm in ('Dense', 'Cycle', 'Butterfly', 'Fixed'):
        yield arm, channel_model.Reader(arm, 256)
    yield 'Dense512', channel_budget.Dense(512)
    for arm in ('Cycle256', 'Layer256'):
        yield arm, channel_groups.Reader(arm, 512)


class TestCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(171)

    @torch.no_grad()
    def test_double_endpoints_and_all_keys_and_values(self):
        x = torch.randint(256, (1, 512))
        for name, model in readers():
            with self.subTest(name=name):
                model.eval().double()
                packed = []
                with ExitStack() as scope:
                    for layer in model.layers:
                        scope.enter_context(layer.qkv.register_forward_hook(
                            lambda module, args, z: packed.append(z)))
                    expected = model(x)
                cache = Cache(model)
                storage = cache.keys + cache.values
                addresses = [t.data_ptr() for t in storage]
                self.assertEqual(len(set(addresses)), 8)
                for t in storage:
                    self.assertEqual(t.shape, (1, model.width//64, 512, 64))
                    t[:, :, -1].fill_(1234.)
                prefix = cache.prefill(x[:, :-1])
                torch.testing.assert_close(prefix, expected[:, -2], rtol=1e-9, atol=1e-9)
                self.assertTrue(all((t[:, :, -1] == 1234.).all() for t in storage))
                before = [t[:, :, :-1].clone() for t in storage]
                final = cache.decode(x[:, -1:])
                torch.testing.assert_close(final, expected[:, -1], rtol=1e-9, atol=1e-9)
                self.assertEqual(addresses, [t.data_ptr() for t in cache.keys + cache.values])
                for t, old in zip(storage, before, strict=True):
                    self.assertTrue(torch.equal(t[:, :, :-1], old))
                for z, k, v in zip(packed, cache.keys, cache.values, strict=True):
                    _, key, value = z.reshape(1, 512, -1, 3, 64).transpose(1, 2).unbind(3)
                    torch.testing.assert_close(k, key, rtol=1e-9, atol=1e-9)
                    torch.testing.assert_close(v, value, rtol=1e-9, atol=1e-9)

    @torch.no_grad()
    def test_repeated_calls_and_prefix_dependence(self):
        model = channel_groups.Reader('Layer256', 512).eval().double()
        cache = Cache(model, capacity=17)
        x = torch.randint(256, (1, 17))
        cache.prefill(x[:, :-1])
        first = cache.decode(x[:, -1:])
        x[:, -1] = (x[:, -1]+1) % 256
        updated = cache.decode(x[:, -1:])
        self.assertFalse(torch.equal(updated, first))
        torch.testing.assert_close(updated, model(x, last=True), rtol=1e-9, atol=1e-9)
        x[:, 0] = (x[:, 0]+1) % 256
        cache.prefill(x[:, :-1])
        fresh = cache.decode(x[:, -1:])
        self.assertFalse(torch.equal(updated, fresh))
        torch.testing.assert_close(fresh, model(x, last=True), rtol=1e-9, atol=1e-9)
        for values in cache.values:
            values[:, :, :-1].zero_()
        deleted = cache.decode(x[:, -1:])
        self.assertGreater(float((fresh-deleted).abs().max()), .001)

    @torch.inference_mode()
    def test_prepared_weights_and_residual_precision(self):
        model = channel_model.Reader('Butterfly', 256).eval()
        x = torch.randint(256, (1, 16))
        with torch.autocast('cpu', dtype=torch.bfloat16):
            expected = model(x)
            cache = Cache(model, capacity=16)
            stages = [m.weight for m in model.modules() if isinstance(m, channel_model.Stage)]
            self.assertEqual(len(stages), 32)
            weights = stages + [cache.readout]
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in weights + cache.keys + cache.values))
            self.assertTrue(torch.equal(cache.readout, model.embed.weight.bfloat16()))
            self.assertEqual(model.embed.weight.dtype, torch.float32)
            residuals = []
            with ExitStack() as scope:
                for m in model.modules():
                    if isinstance(m, torch.nn.LayerNorm):
                        scope.enter_context(m.register_forward_pre_hook(
                            lambda module, args: residuals.append(args[0].dtype)))
                results = [cache.prefill(x[:, :-1]), cache.decode(x[:, -1:])]
            self.assertEqual(residuals, [torch.float32]*18)
            for actual, gold in zip(results, expected[:, -2:].unbind(1), strict=True):
                self.assertEqual(actual.dtype, torch.bfloat16)
                gap = (actual.float().softmax(-1)-gold.float().softmax(-1)).abs()
                self.assertLessEqual(float(gap.max()), .05)
                self.assertLessEqual(float(gap.sum()/2), .05)

    def test_shape_guards(self):
        cache = Cache(channel_model.Reader('Cycle', 256).eval())
        for method, shape in ((cache.prefill, (1, 512)), (cache.prefill, (2, 511)),
                              (cache.decode, (1, 2)), (cache.decode, (2, 1))):
            with self.assertRaises(ValueError):
                method(torch.zeros(shape, dtype=torch.long))


if __name__ == '__main__':
    unittest.main()
