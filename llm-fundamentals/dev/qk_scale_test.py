"""CPU regression checks for F151."""
import random
import unittest
import torch

from crossed import remote
from qk_scale_model import normalize, independent, configure, initial, bound
from qk_scale_verify import NAMES, benchmark, compare, decision


class Scale(unittest.TestCase):
    def test_qkv_gradient(self):
        torch.manual_seed(151)
        z = torch.randn(2, 15, 768, dtype=torch.float64, requires_grad=True)
        y = normalize(z)
        expected = independent(z)
        torch.testing.assert_close(y, expected)
        self.assertTrue(torch.equal(y.view(-1, 3, 64)[:, 2], z.view(-1, 3, 64)[:, 2]))
        cotangent = torch.randn_like(z)
        dy, = torch.autograd.grad(y, z, cotangent)
        ref, = torch.autograd.grad(expected, z, cotangent)
        torch.testing.assert_close(dy, ref)
        self.assertTrue(torch.isfinite(normalize(torch.zeros_like(z))).all())

    def test_before_pooling(self):
        for dtype in (torch.float32, torch.bfloat16):
            z = torch.randn(2, 512, 768).to(dtype)
            z[:, :64] *= 100
            norm = normalize(z)
            self.assertEqual(norm.dtype, z.dtype)
            self.assertLessEqual(bound(norm, True), 8.2)
            def summarize(x):
                return remote(x.view(2, 4, 128, 4, 3, 64)[..., 1:, :], True)
            a, b = summarize(z), summarize(norm)
            self.assertTrue(torch.equal(a[..., 1, :], b[..., 1, :]))
            self.assertFalse(torch.equal(a[..., 0, :], b[..., 0, :]))

    def test_same_initial(self):
        for name in ('DenseRMS', 'CrossRMS'):
            plain = initial(name)
            scaled = configure(initial(name), name)
            for a, b in zip(plain.parameters(), scaled.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            x = torch.randn(2, 11, 256)
            for a, b in zip(plain.layers, scaled.layers):
                torch.testing.assert_close(normalize(a.qkv(x)), b.qkv(x))

    def test_benchmark(self):
        rows = []
        rng = random.Random(151)
        for r in range(3):
            jobs = list(NAMES)
            rng.shuffle(jobs)
            for name in jobs:
                t = 4 if name.endswith('RMS') else 3
                rows.append(dict(name=name, round=r, MiB=100+r, ms=[t-1, t+1, t, t+2, t-2]))
        result = benchmark(rows)
        for name in ('DenseRMS', 'CrossRMS'):
            self.assertEqual(result[name]['peak_MiB'], 102)
            self.assertEqual(result[name]['round_ratios'], [4/3]*3)
        with self.assertRaises(AssertionError):
            benchmark(rows[:-1])

    def test_interpretation(self):
        ok = dict(usable=True, collapse=False, best=.8, report=dict(bpb=.87),
                  validation=[dict(bpb=.85)], max_saturation=5)
        failed = dict(ok, usable=False, collapse=True)
        self.assertEqual(compare(failed, ok)['mode'], 'rescue')
        self.assertTrue(compare(failed, ok)['passed'])
        self.assertFalse(compare(failed, dict(ok, validation=[dict(bpb=.86)]))['passed'])
        self.assertEqual(compare(ok, ok)['mode'], 'preservation')
        self.assertFalse(compare(ok, dict(ok, report=dict(bpb=.93)))['passed'])
        self.assertFalse(compare(ok, failed)['passed'])
        self.assertEqual(compare(dict(ok, usable=False), ok)['mode'], 'inconclusive')
        fits = dict(Dense=failed, DenseRMS=ok, Cross=ok, CrossRMS=ok)
        self.assertTrue(decision(fits)['trial'])
        self.assertFalse(decision(dict(fits, Dense=ok))['trial'])
        self.assertFalse(decision(dict(fits, CrossRMS=dict(ok, max_saturation=6)))['trial'])
