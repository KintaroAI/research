"""F160 CPU checks with synthetic streams, artificial records and random readers."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import check_summary_content as review
from crossed_graph import digest, write
import summary_content as study
import summary_intervention as edit

training = study.training


class Intervention(unittest.TestCase):
    @torch.no_grad()
    def test_native_reference(self):
        for n, (_, t) in study.SHAPES.items():
            with training.enable(n):
                torch.manual_seed(1461)
                model = training.Reader('Cross').eval().requires_grad_(False)
                x, d = torch.randint(256, (2, t))
                error = edit.reference(model, x, d)
                self.assertLess(error, 1e-7)

    @torch.no_grad()
    def test_controls_and_gather(self):
        torch.manual_seed(1462)
        model = training.Reader('Cross').eval().requires_grad_(False)
        raw = torch.randint(256, (4, 1025))
        x, y = raw[:, :-1].contiguous(), raw[:, 1:].contiguous()
        ids = torch.tensor([3, 2])
        bank, loss = edit.validation(model, x, y, 2)
        self.assertGreater(loss, 0.)
        selected = edit.take(bank, ids)
        checks = edit.controls(model, x[:2], y[:2], x[ids], selected)
        for key in ('self_copy', 'zero_copy', 'early', 'donor_prefix', 'recipient_prefix'):
            self.assertTrue(checks[key], key)
        self.assertGreater(checks['changed'], 0)
        self.assertEqual(checks['partition_errors']+checks['readout_errors'], 0)
        measured, hits, errors = edit.measure(model, x[:2], y[:2], selected)
        self.assertEqual(int(errors), 0)
        self.assertEqual(measured.shape, (3, 16, 2))
        direct = edit.replace(model, x[:2], edit.capture(model, x[ids])[1])
        truth = y[:2]
        expected = direct.double().logsumexp(-1) - direct.gather(-1, truth.unsqueeze(-1)).squeeze(-1)
        self.assertAlmostEqual(float(expected.mean()), float(measured[2].sum()/2048), places=5)
        self.assertEqual(int(hits[2].sum()), int((direct.argmax(-1) == truth).sum()))
        with self.assertRaises(AssertionError):
            edit.controls(model, x[:2], y[:2], x[ids.flip(0)], selected)
        with self.assertRaises(AssertionError):
            edit.replace(model, x[:2], selected + [selected[-1]])

    def test_decisions_and_donor_dependence(self):
        effect = np.tile([-1., 1.], 512)
        summary = review.paired(effect)
        self.assertEqual(summary['report_ci95'], [0., 0.])
        self.assertLess(summary['donor_ci95'][0], 0)
        self.assertGreater(summary['donor_ci95'][1], 0)
        def result(change):
            return dict(donor_minus_intact=review.paired(np.full(1024, change)),
                        erased_minus_intact=dict(bpb=.01))
        self.assertEqual(review.decision([result(0), result(.0005)]), 'generic summaries sufficient here')
        self.assertEqual(review.decision([result(.006), result(.004)]), 'inconclusive')
        self.assertEqual(review.decision([result(.006), result(.007)]), 'matched content')
        self.assertEqual(review.decision([result(.006), result(.007+effect)]), 'inconclusive')

    def test_corrupt_stats(self):
        nats = np.ones((3, 65536, 2))
        hits = np.zeros_like(nats, dtype='u1')
        ids = study.assignment(2048)
        with self.assertRaises(AssertionError):
            review.score(nats, hits, ids[::-1], 2048)
        nats[2, 16, 1] = 2.
        with self.assertRaises(AssertionError):
            review.score(nats, hits, ids, 2048)


def fixtures(tmp):
    """An invented upstream manifest and complete stable primary metadata."""
    cache = tmp/'cache'
    cache.mkdir()
    manifest = dict(code=digest(study.HERE/'story_corpus.py'), shards={}, train={})
    rng = np.random.default_rng(146)
    for key, count in (('validation', 524288), ('report', 8388608)):
        path = cache/(key+'.bin')
        path.write_bytes(rng.bytes(count+1))
        manifest[key] = dict(nbytes=count+1, sha=digest(path))
    write(cache/'manifest.json', manifest)
    roots = {n: tmp/str(n) for n in (156, 157)}
    for n, root in roots.items():
        root.mkdir()
        spec = study.read(training.SPECS[n])
        obs = [dict(group=k['group'], metric=k['metric'], count=k['min_count'],
                    value=k['limit'] if k['op'] != '<' else k['limit']/2)
               for k in spec['input'] + spec['control'] + spec['measurement']]
        t = study.SHAPES[n][1]
        setup = dict(**training.identities(n), source=training.base.sources(), torch=torch.__version__,
                     observations=obs, shape=list(study.SHAPES[n]), draws=dict.fromkeys(('1461', '1462'), 'order'),
                     corpus=dict(**manifest, overlaps=0))
        if n == 157:
            with training.enable(157):
                setup.update(training.long.identities())
        write(root/'setup.json', setup)
        final = dict(bpb=1., erased_bpb=1.+.01*(1-256/t), bytes=1638400000, step=100000)
        signed = dict(**training.identities(n), setup_sha=digest(root/'setup.json'),
                      qualified=True, fits={}, stable={})
        for key in training.ORDER[:4]:
            arm, seed = key.split('-')
            checkpoint = root/(key+'-final.pt')
            checkpoint.write_bytes(b'fixture')
            row = dict(arm=arm, seed=int(seed), draw_sha='order', source=setup['source'],
                       final=final, validation=[dict(step=100000, bpb=1.)])
            write(root/(key+'.json'), row)
            signed['stable'][key] = True
            signed['fits'][key] = dict(final=dict(**final, checkpoint_sha=digest(checkpoint)),
                validation=dict(bpb=1.), erased=dict(bpb=final['erased_bpb']), erased_delta=final['erased_bpb']-1.)
        write(root/'verified.json', signed)
    return cache, roots


class Review(unittest.TestCase):
    def test_complete_review_and_damage(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            cache, roots = fixtures(out)
            meta, streams = study.inputs(cache, roots)
            self.assertEqual(streams[156]['report'][0].shape, (4096, 2048))
            self.assertEqual(streams[157]['report'][0].shape, (1024, 8192))
            del streams
            setup = dict(**meta, device='synthetic', seconds=1., pilot={})
            fits = {}
            for n, (_, t) in study.SHAPES.items():
                for seed in study.SEEDS:
                    key = f'F{n}-{seed}'
                    setup['pilot'][key] = dict(reference=0., validation=1., self_copy=True, zero_copy=True,
                        changed=1, readout_errors=0, early=True, donor_prefix=True, recipient_prefix=True,
                        partition_errors=0)
                    is_late = np.arange(65536) % (t//128) >= 2
                    values = (1 + np.outer([0., .01, .02], is_late))[:, :, None]*[16, 112]*math.log(2)
                    file = out/(key+'.npz')
                    np.savez(file, nats=values, hits=np.zeros_like(values, dtype='u1'), ids=study.assignment(t))
                    fits[key] = dict(archive=digest(file), validation=1., archive_errors=[0.]*3,
                                     bpb=[1.+a*(1-256/t) for a in (0., .01, .02)])
            setup['observations'] = study.observations(setup)
            write(out/'setup.json', setup)
            write(out/'measurement.json', dict(device='synthetic', seconds=2., fits=fits,
                                                setup=digest(out/'setup.json')))
            with patch('builtins.print'):
                review.verify(out, cache, roots)
            result = study.read(out/'verified.json')
            self.assertEqual(result['verdict'], 'matched content')
            self.assertAlmostEqual(result['long_minus_short']['1461']['bpb'], .02*(256/2048-256/8192))
            self.assertEqual(result['fits']['F157-1462']['positions']['0-255']['donor_minus_intact'], 0.)
            broken = deepcopy(setup)
            broken['pilot']['F157-1462']['early'] = False
            broken['observations'] = study.observations(broken)
            with self.assertRaises(AssertionError):
                study.admitted(broken, meta)
            (roots[157]/'Cross-1461-final.pt').write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                study.inputs(cache, roots)


if __name__ == '__main__':
    unittest.main()
