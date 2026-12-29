"""CPU tests for F165. Timing fixtures use synthetic clocks only."""
from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import check_channel_cost as check


def fixture():
    order = random.Random(165).sample(('Dense', 'Butterfly', 'Cycle', 'Fixed'), 4)
    setup = dict(device={'name': 'fixture'}, observations=[], seconds=20, rows=[])
    record = dict(device=setup['device'], seconds=300, rows=[])
    expected = {}
    for r in range(4):
        for width in (256, 512, 1024, 2048):
            for arm in order[r:]+order[:r]:
                init = f"{r}-{width}-{'Cycle' if arm == 'Fixed' else arm}"
                meta = dict(seed=1461+r, byte_seed=1591+r, initial=init, rates='rate',
                            batches=f'batch-{r}', parameters=check.counts(width, arm)['parameters'])
                expected[r, width, arm] = meta
                if r == 0:
                    setup['rows'].append(dict(width=width, arm=arm, initial=init))
                # Make the pooled median differ from the median of the round medians.
                ms = dict(Dense=(10, 10, 14, 14), Butterfly=(8, 8, 11, 11),
                          Cycle=(8, 9, 10, 12), Fixed=(15,)*4)[arm][r]
                if width != 2048:
                    ms = 10
                record['rows'].append(dict(
                    **meta, arm=arm, width=width, round=r, shape=[4, 512],
                    peak_bytes=2**32 + r*2**20, steps=88, startup_ns=(50+r)*1000000,
                    meter=[[5., 1.]]*88, sample_ns=[ms*16000000]*4 + [640000000]))
    return setup, record, expected


class CostReview(unittest.TestCase):
    def test_regenerated_streams_and_starts(self):
        import channel_cost
        import torch
        with patch.object(check, 'WIDTHS', (256,)):
            inputs = check.replay_inputs()
        with patch.object(torch.nn.Module, 'cuda', lambda m: m), \
             patch.object(torch.Tensor, 'cuda', lambda x: x):
            for r, width, arm in channel_cost.jobs():
                if width == 256:
                    meta = channel_cost.prepare(arm, width, r, False)[-1]
                    for key, value in inputs[r, width, arm].items():
                        self.assertEqual(meta[key], value)
        for r in range(4):
            self.assertEqual(inputs[r, 256, 'Cycle'], inputs[r, 256, 'Fixed'])
        self.assertEqual(len({row['initial'] for row in inputs.values()}), 12)

    def test_counts(self):
        # Independent anchors from F159 and hand-expanded five-stage Butterfly.
        self.assertEqual(check.counts(256, 'Dense')['parameters'], 3215872)
        self.assertEqual(check.counts(256, 'Cycle')['parameters'], 1643008)
        wide = check.counts(2048, 'Butterfly')
        self.assertEqual(wide['parameters'], 29921280)
        self.assertEqual(wide['projection_parameters'], 29360128)
        self.assertEqual(wide['projection_macs'], 60129542144)
        self.assertEqual(wide['attention_macs'], 8606711808)
        self.assertEqual(wide['readout_macs'], 1073741824)
        self.assertEqual(wide['forward_macs'], 69809995776)
        for width in check.WIDTHS:
            self.assertEqual(check.counts(width, 'Cycle'), check.counts(width, 'Fixed'))
            self.assertEqual(len({check.counts(width, a)['attention_macs'] for a in check.ORDER}), 1)

    def test_clock_and_decisions(self):
        setup, record, expected = fixture()
        results = check.audit(record, setup, expected)
        report = check.aggregate(results)
        self.assertEqual(report['primary'], [1.25, 1.25, 14/11, 14/11])
        self.assertEqual(report['verdict'], 'pass')
        self.assertEqual(report['alternative'], [1.25, 10/9, 1.4, 14/12])
        self.assertEqual(report['alternative_verdict'], 'inconclusive')
        wide = report['widths']['2048']
        self.assertEqual(wide['ratios']['Dense/Butterfly']['overall'], 14/11)
        dense = wide['arms']['Dense']
        self.assertEqual(dense['ms'], 14)
        self.assertEqual(dense['by_round_ms'], [10, 10, 14, 14])
        self.assertEqual(dense['targets_per_second'], 2048000/14)
        self.assertEqual(dense['peak_MiB'], 4099)
        self.assertEqual(dense['startup_ms'], 51.5)
        for r in range(4):
            results[r, 2048, 'Butterfly']['sample_ns'] = [15*16000000]*5
            verdict = check.aggregate(results)['verdict']
            self.assertEqual(verdict, 'miss' if r == 3 else 'inconclusive')

    def test_damaged_record(self):
        setup, record, expected = fixture()
        for key, changed in [('round', 3), ('width', 1024), ('shape', [8, 256]),
                             ('arm', 'Fixed'), ('seed', 1450), ('byte_seed', 123),
                             ('parameters', 10000), ('peak_bytes', 1024), ('steps', 87),
                             ('sample_ns', [16]*4), ('sample_ns', [0]*5), ('startup_ns', -1),
                             ('meter', [[5., 1.]]*87), ('meter', [[5., float('nan')]]*88),
                             ('rates', 'changed'), ('batches', 'changed'), ('initial', 'changed')]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                bad = deepcopy(record)
                bad['rows'][0][key] = changed
                check.audit(bad, setup, expected)
        for change in (dict(seconds=1), dict(seconds=701), dict(device={}),
                       dict(rows=record['rows'][:-1]), dict(rows=record['rows'][::-1])):
            with self.assertRaises(AssertionError):
                check.audit(record | change, setup, expected)
        setup['rows'][1]['initial'] = 'changed'
        with self.assertRaises(AssertionError):
            check.audit(record, setup, expected)

    def test_verified_report(self):
        import channel_cost
        from crossed_graph import digest, write
        setup, record, expected = fixture()
        with tempfile.TemporaryDirectory() as folder, patch.object(channel_cost, 'admitted') as gate, \
             patch.object(check, 'replay_inputs', return_value=expected), patch('builtins.print'):
            out = Path(folder)
            write(out/'setup.json', setup)
            record['setup'] = digest(out/'setup.json')
            write(out/'timing.json', record)
            check.verify(out)
            gate.assert_called_once_with(setup)
            report = json.loads((out/'verified.json').read_text())
            self.assertEqual(report['seconds'], 320)
            self.assertEqual(report['timing'], digest(out/'timing.json'))
            self.assertEqual(report['setup'], record['setup'])
            write(out/'setup.json', setup | {'seconds': 21})
            with self.assertRaises(AssertionError):
                check.verify(out)


if __name__ == '__main__':
    unittest.main()
