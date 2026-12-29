"""F167 CPU audit fixtures. No fitted data or GPU needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import check_channel_budget as check
from check_channel_budget import old, train
from crossed_graph import digest, flat, write
from normalized_cost import signature
from test_check_channel_stories import fixture


def fit(arm, seed, bpb, seconds):
    trial = fixture(arm, seed, bpb)
    trial.update(seconds=seconds, rates='rates', draws=str(seed), targets=40960000)
    for point in trial['history']:
        point['seconds'] = seconds*point['step']/20000
    return trial


def pair_group():
    wide = {f'Cycle-{s}': fit('Cycle', s, 1.25, 90.) for s in old.SEEDS}
    small = {f'Dense512-{s}': fit('Dense', s, 1.2, 100.) for s in old.SEEDS}
    return dict(device={}, fits=small, wide_fits=wide, budget_ok=True)


def save_fixture(folder, width, arm, seed, info, wide):
    device = info['devices'][str(wide)]
    row = fit(arm, seed, 1.2, 100. if arm == 'Dense' else 80.)
    label = f'{arm}-{seed}'
    checkpoint, meter = folder/(label+'.pt'), folder/(label+'.npy')
    checkpoint.write_bytes(f'{width}-{label}'.encode())
    np.save(meter, np.ones((20000, 2), dtype=np.float32))
    setup = folder if width == wide else folder.parent
    count = (old.counts(width, arm)['parameters'] if width == wide else check.parameters(width))
    row.update(width=width, device=device, setup=digest(setup/'setup.json'), parameters=count,
               initial='Cycle' if arm == 'Fixed' else arm, checkpoint=digest(checkpoint),
               meter=digest(meter), draws=info['draws'][str(seed)], rates=info['rates'])
    write(folder/(label+'.json'), row)


def fake_reload(_path, row, _data, bad):
    return dict(embed='shared', fp64=0., max_gap=0., finite=True, bad_meter=bad,
                validation=row['history'][-1], report=row['report'])


class BudgetReview(unittest.TestCase):
    def test_order_parameters_and_regenerated_initial_weights(self):
        self.assertEqual(check.COMPACT, train.WIDTHS)
        self.assertEqual(list(check.jobs(1024)),
                         [(384, 1461), (512, 1461), (512, 1462), (384, 1462)])
        self.assertEqual([w for w, _ in check.jobs(2048)], [512, 768, 1024, 1024, 768, 512])
        for width, count in ((384, 7183104), (512, 12723200), (768, 28521984), (1024, 50612224)):
            self.assertEqual(check.parameters(width), count)
            torch.manual_seed(1462)
            model = train.Dense(width)
            self.assertEqual(signature(flat(model)), check.initial_hash(width, 1462))

    def test_directional_thresholds(self):
        group = pair_group()
        def result():
            return check.compare(2048, 'Cycle', 512, group)
        self.assertEqual(result()['verdict'], 'wide')
        self.assertEqual(result()['wide_parameters'], 13144064)
        self.assertEqual(result()['dense_parameters'], 12723200)
        self.assertEqual(result()['pairs'][0]['wide_over_dense_seconds'], .9)
        self.assertAlmostEqual(result()['pairs'][1]['dense_over_wide_seconds'], 10/9)
        self.assertAlmostEqual(result()['pairs'][0]['gap'], .05)
        for s in old.SEEDS:
            group['wide_fits'][f'Cycle-{s}'] = fit('Cycle', s, 1.15, 110.)
        self.assertEqual(result()['verdict'], 'wide')
        for s in old.SEEDS:
            group['wide_fits'][f'Cycle-{s}'] = fit('Cycle', s, 1.15, 110.01)
        self.assertEqual(result()['verdict'], 'tradeoff')
        for s in old.SEEDS:
            group['wide_fits'][f'Cycle-{s}'] = fit('Cycle', s, 1.25, 100.)
        self.assertEqual(result()['verdict'], 'compact')
        group['wide_fits']['Cycle-1462'] = fit('Cycle', 1462, 1.2, 112.)
        self.assertEqual(result()['verdict'], 'compact')
        group['wide_fits']['Cycle-1462'] = fit('Cycle', 1462, 1.2, 111.)
        self.assertEqual(result()['verdict'], 'tradeoff')

    def test_missing_or_ineligible_controls(self):
        def verdict(group):
            return check.compare(2048, 'Cycle', 512, group)['verdict']
        group = pair_group()
        self.assertEqual(verdict(group | dict(budget_ok=False)), 'descriptive')
        group['fits']['Dense512-1462']['report']['bpb'] = 1.5
        self.assertEqual(verdict(group), 'descriptive')
        group = pair_group()
        group['wide_fits']['Cycle-1461'].update(status='bigram', report=None)
        self.assertEqual(verdict(group), 'descriptive')
        del group['wide_fits']['Cycle-1461']
        self.assertEqual(verdict(group), 'descriptive')
        for field, value in (('rates', 'flat'), ('draws', 'other'), ('targets', 20000)):
            group = pair_group()
            group['fits']['Dense512-1461'][field] = value
            with self.assertRaises(AssertionError):
                verdict(group)

    def test_record_metadata(self):
        info = dict(devices={'2048': dict(name='4090')}, bigram=3.3)
        row = fit('Dense', 1461, 1.2, 100.)
        row.update(width=512, parameters=12723200, setup='test', device=info['devices']['2048'])
        args = (info, 'test', 2048, 512, 1461, {1461: '1461'}, 'rates')
        check.check_record(row, *args)
        for k, v in (('arm', 'Fixed'), ('width', 768), ('seed', 1462), ('setup', 'wrong'),
                     ('rates', 'flat'), ('draws', '1462'), ('device', dict(name='3090')),
                     ('parameters', 13144064), ('history', row['history'][1:])):
            with self.assertRaises(AssertionError):
                check.check_record(row | {k: v}, *args)

    def test_reload_real_six_head_model_on_cpu(self):
        x = torch.arange(16)[None]
        row = fit('Dense', 1461, 1.2, 100.)
        torch.manual_seed(1461)
        model = train.Dense(384)
        row.update(width=384, initial=signature(flat(model)))
        with torch.no_grad():
            model.embed.weight[5, 0] += .1
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch.nn.Module, 'cuda', lambda m: m), \
             patch.object(old, 'evaluate', side_effect=[row['history'][-1], row['report']]):
            path = Path(tmp)/'dense.pt'
            torch.save(model.state_dict(), path)
            data = {'validation': (x, x), 'report': (x, x)}
            verified = check.reload_fit(path, row, data, 0)
            self.assertLess(verified['fp64'], 1e-7)
            self.assertEqual(verified['max_gap'], 0.)
            with self.assertRaises(AssertionError):
                check.reload_fit(path, row | {'initial': 'wrong'}, data, 0)
            torch.save(model.double().state_dict(), path)
            with self.assertRaises(AssertionError):
                check.reload_fit(path, row, data, 0)

    def test_end_to_end_and_damaged_records(self):
        schedules = old.schedules()
        with tempfile.TemporaryDirectory() as tmp, patch.object(train, 'admitted'), \
             patch('channel_stories.admitted'), patch.object(old, 'open_inputs', return_value={}), \
             patch.object(check, 'reload_fit', fake_reload), patch.object(old, 'reload_fit', fake_reload), \
             patch.object(old, 'schedules', return_value=schedules), patch('builtins.print'):
            out = Path(tmp)
            full, cost = out/'full', out/'cost'
            full.mkdir()
            cost.mkdir()
            devices = {str(w): dict(name=str(w)) for w in old.WIDTHS}
            draws, rates = schedules
            origin = dict(devices=devices, bigram=3.3, rates=rates,
                          draws={str(k): v for k, v in draws.items()},
                          checks={k: dict(rows=[dict(arm=a, initial=a if a != 'Fixed' else 'Cycle')
                                               for a in old.ORDER]) for k in devices})
            write(out/'manifest.json', origin)
            write(cost/'verified.json', origin)
            write(full/'setup.json', origin)
            starts = {str(s): 'Dense' for s in old.SEEDS}
            info = dict(origin, setup166=digest(full/'setup.json'),
                        checks={str(k): dict(rows=[dict(width=w, reference=dict(initial=starts))
                                                 for w in widths])
                                for k, widths in check.COMPACT.items()})
            write(out/'setup.json', info)
            for wide in old.WIDTHS:
                key = str(wide)
                folder = full/key
                folder.mkdir()
                write(folder/'setup.json', origin)
                for arm, seed in old.JOBS:
                    save_fixture(folder, wide, arm, seed, origin, wide)
                with patch('normalized_cost.device', return_value=devices[key]):
                    old.verify(full, out, cost, wide)
                group = out/key
                group.mkdir()
                write(group/'setup.json', info)
                for width, seed in check.jobs(wide):
                    folder = group/str(width)
                    folder.mkdir(exist_ok=True)
                    save_fixture(folder, width, 'Dense', seed, info, wide)
                with patch.object(check, 'device', return_value=devices[key]):
                    check.verify(out, out, cost, full, wide)
            prior = old.report(full, out, cost)
            result = check.report(out, out, cost, full)
            self.assertEqual(result['primary'], 'Cycle2048-Dense512')
            self.assertEqual(result['verdict'], 'wide')
            cases = result['comparisons']
            self.assertEqual(len(cases), 7)
            self.assertEqual(cases['Cycle2048-Dense1024']['kind'], 'time')
            self.assertEqual(cases['Butterfly1024-Dense512']['kind'], 'parameters')
            marks = result['widths']['1024']['fits']['Dense384-1461']['crossings']
            self.assertEqual(marks['1.5']['step'], 8000)
            self.assertEqual(marks['1.2']['step'], 12000)
            write(full/'verified.json', prior | {'bigram': 3.4})
            with self.assertRaises(AssertionError):
                check.report(out, out, cost, full)
            write(full/'verified.json', prior)
            (out/'2048'/'768'/'Dense-1462.npy').write_bytes(b'broken')
            with self.assertRaises(AssertionError):
                check.report(out, out, cost, full)


if __name__ == '__main__':
    unittest.main()
