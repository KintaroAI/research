"""F166 review fixtures. No fitting, GPU or external data required."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import channel_stories as train
import check_channel_stories as check
from crossed_graph import digest, flat, write
from normalized_cost import signature


def fixture(arm='Dense', seed=1461, bpb=1.2):
    duration = dict(Dense=200., Cycle=100., Fixed=150., Butterfly=400.)[arm]
    history = [dict(step=s, seconds=duration*s/20000, bpb=max(1.1, 2.5-s/8000), accuracy=.625)
               for s in train.EVAL]
    report = dict(bpb=bpb, accuracy=.75, position=[bpb]*512)
    return dict(arm=arm, seed=seed, status='complete', step=20000, history=history,
                report=report, seconds=duration)


def fits(cycle, fixed=(1.26, 1.26), dense=(1.2, 1.2)):
    scores = dict(Cycle=cycle, Dense=dense, Fixed=fixed, Butterfly=(1.16, 1.27))
    return {f'{a}-{s}': fixture(a, s, scores[a][s-1461]) for a, s in check.JOBS}


class StoriesReview(unittest.TestCase):
    def test_schedules(self):
        draws, rates = check.schedules()
        self.assertEqual(rates, signature(train.rates()))
        for seed in train.SEEDS:
            self.assertEqual(draws[seed], signature(train.draws(seed)))
        self.assertNotEqual(draws[1461], draws[1462])
        self.assertEqual(check.STEPS, train.EVAL)
        self.assertEqual(check.JOBS, [(a, s) for s, arms in zip(train.SEEDS,
                         (train.ARMS, train.ARMS[::-1])) for a in arms])

    def test_bytes_and_scores(self):
        raw = np.random.default_rng(166).integers(256, size=2049, dtype='u1')
        x, y = check.shifted(raw, 2048)
        self.assertEqual(y[0, -1], x[1, 0])
        self.assertEqual(y[-1, -1], raw[-1])
        z = torch.zeros(4, 512, 256)
        bits, _ = check.log_scores(z, y)
        self.assertEqual(bits.dtype, torch.float64)
        self.assertTrue(torch.equal(bits, torch.full_like(bits, 8.)))
        z.scatter_(-1, y[..., None], 30.)
        bits, hits = check.log_scores(z, y)
        self.assertTrue(hits.all() and (bits < 1e-5).all())
        wrong, hits = check.log_scores(z.roll(1, -1), y)
        self.assertFalse(hits.any())
        self.assertTrue((wrong > 40).all())
        scores = fixture()['report']
        self.assertEqual(check.compare(scores, scores, 'report'), 0)
        for key, value in [('accuracy', .5), ('bpb', 1.200011),
                           ('position', [1.2]*511+[1.200011])]:
            with self.assertRaises(AssertionError):
                check.compare(scores | {key: value}, scores, 'report')

    def test_batchwise_fp64(self):
        # Keep the real batch size and position layout. Use a deterministic byte logit table.
        def toy(x):
            return torch.nn.functional.one_hot(x, 256).bfloat16()*4
        raw = np.random.default_rng(166).integers(256, size=4097, dtype='u1')
        x, y = check.shifted(raw, 4096)
        with patch.dict(check.TARGETS, report=4096), \
             patch.object(torch, 'autocast', return_value=torch.no_grad()):
            actual = check.evaluate(toy, (x, y), 'report')
            bits, hits = train.score(toy(x), y)
            expected = dict(accuracy=hits.double().mean().item(), bpb=bits.mean().item(),
                            position=bits.mean(0).tolist())
            self.assertLess(check.compare(actual, expected, 'report'), check.TOL)

    def test_stops(self):
        row = fixture()
        check.check_history(row, 3.3)
        subset = [p for p in row['history'] if p['step'] <= 6000]
        partial = dict(row, history=subset, status='timeout', step=6000, report=None)
        check.check_history(partial, 3.3)
        check.check_history(dict(partial, history=subset[:-1], status='nonfinite'), 3.3)
        with self.assertRaises(AssertionError):
            check.check_history(dict(partial, history=subset[:-1]), 3.3)
        subset[-1]['bpb'] = 4.
        check.check_history(dict(partial, status='bigram'), 3.3)
        with self.assertRaises(AssertionError):
            check.check_history(row, 3.3)  # Continued after the failed control.
        subset[-1]['bpb'] = subset[-2]['bpb'] = 2.9
        self.assertEqual(train.stop(subset, 3.3), 'regression')
        check.check_history(dict(partial, status='regression'), 3.3)
        subset[-2]['bpb'] = subset[-3]['bpb']+.5
        with self.assertRaises(AssertionError):
            check.check_history(dict(partial, status='regression'), 3.3)
        # A drop at 2k itself does not yet count.
        subset[-3]['bpb'] = 3.
        check.check_history(partial, 3.3)

    def test_clock_and_verdicts(self):
        summary = check.summarize(1024, {}, fits((1.25, 1.25)))
        self.assertTrue(summary['complete'] and summary['dense_ok'])
        self.assertEqual(summary['verdict'], 'pass')
        contrasts = summary['contrasts']
        self.assertEqual(contrasts['Fixed']['verdict'], 'fail')
        self.assertEqual(contrasts['Butterfly']['verdict'], 'inconclusive')
        self.assertEqual(contrasts['Cycle-Fixed']['verdict'], 'pass')
        self.assertEqual(summary['fits']['Butterfly-1461']['at_dense']['step'], 10000)
        self.assertEqual(summary['fits']['Cycle-1461']['at_dense']['step'], 20000)
        marks = summary['fits']['Dense-1461']['crossings']
        self.assertEqual(marks['1.5']['step'], 8000)
        self.assertEqual(marks['1.2']['step'], 12000)
        for pair, verdict in [((1.3, 1.4), 'fail'), ((1.2, 1.3), 'inconclusive')]:
            self.assertEqual(check.summarize(2048, {}, fits(pair))['verdict'], verdict)
        weak = fits((1.2, 1.2), dense=(1.5, 1.2))
        self.assertEqual(check.summarize(2048, {}, weak)['verdict'], 'descriptive')
        partial = fits((1.2, 1.2))
        del partial['Cycle-1462']
        summary = check.summarize(1024, {}, partial)
        self.assertEqual(summary['verdict'], 'descriptive')
        self.assertIsNone(summary['contrasts']['Cycle']['gaps'][1])

    def test_saved_meter(self):
        row = fixture()
        meter = np.ones((20000, 2), dtype=np.float32)
        self.assertEqual(check.check_meter(meter, row), 0)
        for invalid in (meter[:-1], meter.astype(np.float64)):
            with self.assertRaises(AssertionError):
                check.check_meter(invalid, row)
        meter[-1, 1] = np.inf
        with self.assertRaises(AssertionError):
            check.check_meter(meter, row)
        row.update(status='nonfinite', history=row['history'][:-1])
        self.assertEqual(check.check_meter(meter, row), 1)
        meter[2, 1] = np.nan
        with self.assertRaises(AssertionError):
            check.check_meter(meter, row)

    def test_mismatched_records(self):
        info = dict(devices={'1024': {'name': 'fixture'}}, bigram=3.3)
        row = fixture('Cycle') | dict(setup='setup', width=1024, rates='rates', draws='first',
                                      parameters=6572032, device=info['devices']['1024'])
        args = (info, 'setup', 1024, 'Cycle', 1461, {1461: 'first', 1462: 'second'}, 'rates')
        check.check_record(row, *args)
        for bad in [dict(width=2048), dict(draws='second'), dict(seed=1462), dict(device={}),
                    dict(setup='unknown'), dict(rates='flat'), dict(parameters=1),
                    dict(history=row['history'][1:])]:
            with self.assertRaises(AssertionError):
                check.check_record(row | bad, *args)
        rows = {'Cycle-1461': dict(embed='same', initial='a'),
                'Fixed-1461': dict(embed='same', initial='b')}
        with self.assertRaises(AssertionError):
            check.paired_starts(rows)
        rows['Fixed-1461'] = dict(embed='other', initial='a')
        with self.assertRaises(AssertionError):
            check.paired_starts(rows)

    def test_cpu_checkpoint_and_direct_softmax(self):
        x = torch.arange(16)[None]
        row = fixture('Cycle')
        torch.manual_seed(row['seed'])
        model = check.Reader('Cycle', 256)
        row.update(width=256, initial=signature(flat(model)), parameters=flat(model).numel())
        with torch.no_grad():
            model.embed.weight[3, 0] += .01
        with tempfile.TemporaryDirectory() as temp, patch.object(torch.nn.Module, 'cuda', lambda m: m), \
             patch.object(check, 'evaluate', side_effect=[row['history'][-1], row['report']]):
            path = Path(temp)/'fit.pt'
            torch.save(model.state_dict(), path)
            data = {'report': (x, x), 'validation': (x, x)}
            result = check.reload_fit(path, row, data, 0)
            self.assertLess(result['fp64'], 1e-7)
            torch.save(model.double().state_dict(), path)
            with self.assertRaises(AssertionError):
                check.reload_fit(path, row, data, 0)

    def test_end_to_end_fixture(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'admitted'), \
             patch.object(check, 'open_inputs', return_value={}), patch('builtins.print'):
            out = Path(tmp)
            devices = {str(w): dict(name=str(w)) for w in check.WIDTHS}
            draws, rates = check.schedules()
            info = dict(devices=devices, draws={str(k): v for k, v in draws.items()},
                        bigram=3.3, rates=rates, checks={k: dict(rows=[
                            dict(arm=a, initial=a if a != 'Fixed' else 'Cycle') for a in check.ORDER])
                            for k in devices})
            prior = out/'prior'
            prior.mkdir()
            write(out/'setup.json', info)
            write(out/'manifest.json', info)
            write(prior/'verified.json', info)
            # Stand in for the matched GPU only. Exercise real data and model checks separately.
            def replay(_path, row, _data, bad):
                return dict(embed='shared', fp64=0, max_gap=0, finite=True, bad_meter=bad,
                            validation=row['history'][-1], report=row['report'])
            for width in check.WIDTHS:
                folder = out/str(width)
                folder.mkdir()
                for label, row in fits((1.24, 1.25)).items():
                    checkpoint, meter = folder/(label+'.pt'), folder/(label+'.npy')
                    checkpoint.write_bytes(label.encode())
                    np.save(meter, np.ones((20000, 2), np.float32))
                    row.update(setup=digest(out/'setup.json'), width=width, device=devices[str(width)],
                               parameters=check.counts(width, row['arm'])['parameters'], rates=rates,
                               draws=draws[row['seed']], meter=digest(meter), checkpoint=digest(checkpoint),
                               initial='Cycle' if row['arm'] == 'Fixed' else row['arm'])
                    write(folder/(label+'.json'), row)
                with patch.object(check, 'reload_fit', replay), \
                     patch('normalized_cost.device', return_value=devices[str(width)]):
                    check.verify(out, out, prior, width)
            result = check.report(out, out, prior)
            self.assertEqual(result['widths']['2048']['verdict'], 'pass')
            (out/'1024'/'Cycle-1461.pt').write_bytes(b'changed')
            with self.assertRaises(AssertionError):
                check.report(out, out, prior)


if __name__ == '__main__':
    unittest.main()
