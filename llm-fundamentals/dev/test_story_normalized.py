"""CPU-only adapter checks. Optionally set STORY_NORMALIZED_CACHE to F146's cache."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import check_story_depth as audit
import check_story_long
import check_story_name
import crossed
import crossed_decode
import qk_scale_model
import story_attention
import story_depth
import story_layers
import story_long
import story_name
import story_pair
import story_sample
import story_normalized as norm


def tokens(width):
    folder = os.environ.get('STORY_NORMALIZED_CACHE')
    if folder:
        raw = np.fromfile(Path(folder)/'validation.bin', dtype='u1', count=width)
        assert len(raw) == width
        return torch.tensor(raw, dtype=torch.long)
    return torch.randint(256, (width,), generator=torch.Generator().manual_seed(151))


def make(arm):
    # Only the final .cuda() is replaced. Exercise the original constructor.
    with patch.object(torch.nn.Module, 'cuda', lambda model: model):
        return story_depth.reader(arm, 1461).eval()


class Adapter(unittest.TestCase):
    def test_f151_projection(self):
        rng = torch.Generator().manual_seed(151)
        for width in (192, 256):
            for dtype in (torch.float32, torch.bfloat16, torch.float64):
                x = torch.randn(2, 5, 3*width, generator=rng, dtype=dtype, requires_grad=True)
                actual = norm.normalize(x)
                # F151 takes four heads. Its extra all-zero head cannot affect Small.
                expected = qk_scale_model.normalize(F.pad(x, (0, 3*(256-width))))[..., :3*width]
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(x.reshape(-1, 3, 64)[:, 2], actual.reshape(-1, 3, 64)[:, 2]))
                adjoint = torch.randn(x.shape, generator=rng, dtype=dtype)
                self.assertTrue(torch.equal(torch.autograd.grad(expected, x, adjoint)[0],
                                            torch.autograd.grad(actual, x, adjoint)[0]))
                self.assertTrue(torch.isfinite(norm.normalize(torch.zeros_like(x))).all())

    def test_scope(self):
        modules = (story_depth, audit, story_sample, story_attention, check_story_name,
                   check_story_long.short, story_long.base, story_pair.sampling, crossed_decode)
        readers = [m.Reader for m in modules]
        old = (audit.f143.attention, story_sample.Stream, story_name.Stream,
               story_layers.examine, story_name.T, check_story_name.WIDTH, story_sample.T)
        plain = make('Cross')
        with self.assertRaisesRegex(RuntimeError, 'leave'):
            with norm.normalized(capacity=8192):
                for module in modules:
                    self.assertIs(module.Reader, norm.Reader)
                self.assertIs(story_name.Stream, story_sample.Stream)
                self.assertIs(story_name.load_model, audit.load_model)
                self.assertIs(story_layers.load_model, audit.load_model)
                self.assertIs(audit.f143.attention, norm.reference_attention)
                self.assertEqual((story_name.T, check_story_name.WIDTH, story_sample.T), (8192,)*3)
                with norm.normalized(capacity=2048):
                    self.assertEqual(story_sample.T, 2048)
                    scaled = make('Cross')
                    self.assertEqual(len(scaled.layers[0].qkv._forward_hooks), 1)
                self.assertEqual(story_sample.T, 8192)
                self.assertFalse(plain.layers[0].qkv._forward_hooks)
                with story_long.native():
                    self.assertEqual((story_depth.B, story_depth.T), (2, 8192))
                    self.assertIsInstance(make('Dense'), norm.Reader)
                raise RuntimeError('leave')
        self.assertEqual(readers, [m.Reader for m in modules])
        self.assertEqual(old, (audit.f143.attention, story_sample.Stream, story_name.Stream,
                               story_layers.examine, story_name.T, check_story_name.WIDTH, story_sample.T))
        self.assertFalse(make('Small').layers[0].qkv._forward_hooks)
        self.assertEqual(len(scaled.layers[0].qkv._forward_hooks), 1)
        with self.assertRaises(ValueError):
            with norm.normalized(capacity=1024):
                pass

    @torch.no_grad()
    def test_reference_detects_missing_intervention(self):
        with norm.normalized(), patch.object(audit.f143, 'attention', norm._plain_attention):
            with self.assertRaises(AssertionError):
                audit.fp64_check(make('Small'), 'Small', tokens(384))

    @torch.no_grad()
    def test_native_reference_and_cache(self):
        for width in (2048, 8192):
            x = tokens(width)
            with norm.normalized(capacity=width), tempfile.TemporaryDirectory() as folder:
                for arm in story_depth.ARMS:
                    with self.subTest(width=width, arm=arm):
                        model = make(arm)
                        torch.manual_seed(1461)
                        plain = crossed.Reader('Cross' if arm == 'Exact' else arm)
                        self.assertEqual(model.state_dict().keys(), plain.state_dict().keys())
                        for k, w in plain.state_dict().items():
                            self.assertTrue(torch.equal(w, model.state_dict()[k]), k)
                        path = Path(folder)/f'{arm}-1461-final.pt'
                        torch.save(model.state_dict(), path)
                        digest = audit.digest(path)
                        label = f'{arm}-1461'
                        prior = dict(fits={label: dict(final=dict(checkpoint_sha=digest))})
                        name_model = story_name.reader(path.parent, prior, label)
                        with patch.object(torch.nn.Module, 'cuda', lambda m: m):
                            name_check = check_story_name.load_reader(path.parent, label, digest)
                        model = check_story_long.short.load_model(path, arm)
                        for loaded in (model, name_model, name_check):
                            self.assertIsInstance(loaded, norm.Reader)
                            self.assertEqual(loaded.kind, name_model.kind)
                        for erase in ([False, True] if arm in ('Tree', 'Cross') else [False]):
                            captures = []
                            handle = model.register_forward_hook(lambda mod, args, out: captures.append(out))
                            try:
                                err = audit.fp64_check(model, arm, x, erase=erase)
                            finally:
                                handle.remove()
                            self.assertEqual(len(captures), 1)
                            self.assertLess(err, 1e-8)
                            # Cross the second block boundary so the first real mean participates.
                            stream = story_sample.Stream(model.double(), 1, erase=erase)
                            serial = torch.stack([stream.step(byte.view(1)) for byte in x[:259]], 1)
                            expected = captures[0][:, :259]
                            torch.testing.assert_close(serial, expected, rtol=1e-9, atol=1e-9)
                            delta = float((serial-expected).abs().max())
                            print(width, arm, 'erase', erase, 'reference', err, 'cache', delta, flush=True)
                        if arm == 'Cross':
                            stream = crossed_decode.Cache(model, width)
                            serial = torch.stack([stream.step(byte) for byte in x[:259]])
                            torch.testing.assert_close(serial, model(x[None])[0, :259], rtol=1e-9, atol=1e-9)

    @torch.no_grad()
    def test_diagnostics(self):
        with norm.normalized():
            for arm in story_depth.ARMS:
                with self.subTest(arm=arm):
                    model = make(arm).double()
                    x = tokens(2048)[None]
                    top = story_attention.inspect(model, x, model.kind)
                    rows = story_layers.diagnostic(model, x)
                    self.assertEqual(len(rows), 4)
                    self.assertEqual(top['n'], 16*(3 if arm == 'Small' else 4))
                    for k in ('bits', 'near_one', 'query_rms', 'key_rms'):
                        self.assertAlmostEqual(top[k], rows[0][k], places=9)
                    for row in rows:
                        self.assertLess(row['max_error'], 1e-8)
                        self.assertAlmostEqual(row['query_rms'], 1., places=4)
                        self.assertAlmostEqual(row['key_rms'], 1., places=4)

    @unittest.skipUnless(os.environ.get('STORY_NORMALIZED_F151') and os.environ.get('STORY_NORMALIZED_CACHE'),
                         'optional F151 checkpoint and F146 validation replay')
    @torch.no_grad()
    def test_saved_f151(self):
        root = Path(os.environ['STORY_NORMALIZED_F151'])
        cache = Path(os.environ['STORY_NORMALIZED_CACHE'])
        history = json.loads((root/'verified.json').read_text())['fits']
        x = torch.tensor(np.fromfile(cache/'validation.bin', dtype='u1', count=8*2048), dtype=torch.long)
        with norm.normalized():
            for arm in ('Dense', 'Cross'):
                name = arm+'RMS'
                path = root/f'{name}-20000.pt'
                saved = history[name]['validation'][-1]
                self.assertEqual(saved['sha'], audit.digest(path))
                model = audit.load_model(path, arm)
                original = qk_scale_model.configure(crossed.Reader(arm), name).eval()
                original.load_state_dict(model.state_dict())
                for width in (2048, 8192):
                    sample = x[:width]
                    error = audit.fp64_check(model, arm, sample)
                    torch.testing.assert_close(model.double()(sample[None]), original.double()(sample[None]),
                                               atol=0., rtol=0.)
                    print('F151', arm, width, 'FP64 error', error, flush=True)
                diagnostics = story_layers.diagnostic(model, x.view(8, 2048))
                for key in ('near_one', 'bits', 'query_rms', 'key_rms'):
                    self.assertAlmostEqual(diagnostics[0][key], saved['attention'][key], places=10)
                self.assertFalse(torch.cuda.is_initialized())

    @torch.no_grad()
    def test_paired_samples(self):
        before = torch.get_num_threads()
        try:
            with norm.normalized(), tempfile.TemporaryDirectory() as folder, \
                    patch.multiple(story_sample, N=4, PROMPTS=('A short tale. ',)):
                out = Path(folder)
                for arm in ('Dense', 'Cross'):
                    torch.save(make(arm).state_dict(), out/f'{arm}-1461-final.pt')
                for sample, width in ((story_pair.sample, 2048), (story_long.sample, 8192)):
                    sample(out)
                    data = json.loads((out/'samples.json').read_text())
                    self.assertEqual(data.get('capacity', 2048), width)
                    self.assertEqual(len(data['fits']), 2)
                    for fit in data['fits'].values():
                        self.assertLess(fit['rows'][0]['max_error'], 1e-8)
        finally:
            torch.set_num_threads(before)

    @torch.no_grad()
    def test_paired_name_readout(self):
        docs = [dict(story='Mia saw Mia.'), dict(story='Emma told a story to Emma.')]
        for width in (2048, 8192):
            with norm.normalized(capacity=width):
                rows = check_story_name.select(docs, set())[0]
                ids = check_story_name.contexts(rows, docs)
                local = story_name.expand(rows, docs)
                self.assertTrue(np.array_equal(local.numpy(), ids))
                m = make('Cross').double()
                pred = story_name.score(m, rows, local, device='cpu')
                ref = check_story_name.log_scores(m, rows, ids, False, 'cpu')
                np.testing.assert_allclose(pred, ref, rtol=1e-12, atol=1e-12)
                self.assertLess(story_name.stream_error(m, rows[0], local[0]), 1e-8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
