"""Small independent F123 tests. No training, experiment archives or GPUs."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_notice as audit


def blank(n):
    online = np.zeros((n, 128, 2), np.float32)
    online[:, :, 1] = -1
    return dict(online=online, checks=np.full((n, 128), -1, np.float32), updates=np.zeros(n, np.uint8))


def stamp(*values):
    step, model, opt = zip(*values, strict=True)
    return dict(steps=list(step), models=list(model), optimizers=list(opt))


class Activation(unittest.TestCase):
    def test_overlap_checks_include_last_fragment_and_earlier_acceptances(self):
        a, b = b'a'*81+b'r'*48, b'b'*129
        audit.separated([[a]], [[b]])
        with self.assertRaises(AssertionError):
            audit.separated([[a]], [[b'r'*48+b'z'*81]])
        with self.assertRaises(AssertionError):
            audit.separated([], [[a, b], [b]])

    def test_disjoint_windows_and_sample_variance(self):
        x = np.r_[np.full(32, 999), np.tile([0., 2.], 128), np.full(32, 1.938)]
        self.assertIsNone(audit.crossing(x))   # Using population variance triggers here.
        x[-32:] += .003
        self.assertEqual(audit.crossing(x), 320)
        self.assertIsNone(audit.crossing(x[64:]))
        self.assertIsNone(audit.crossing(np.ones(320)))
        # Strict threshold, and the first 32 rows of a block do not count.
        trial = np.full(128, .03)
        trial[:32] = 100
        self.assertIsNone(audit.crossing(np.zeros(128), trial))
        trial[-1] += 1e-4
        self.assertEqual(audit.crossing(np.zeros(128), trial), 128)

    def test_progress_stops_at_promotion_and_competes_on_prefix(self):
        trace = blank(128)
        trace['checks'][32:64] = .04
        trace['online'][64:, :, 1] = 0
        trace['online'][64, :32, 0] = 1
        trace['updates'][64] = 1
        with patch.object(audit, 'END', 128):
            t, alerts, snapshots, paid = audit.audit_trace('Progress', trace)
            self.assertEqual((t, alerts, snapshots), (64, {'Progress': 64}, (0,)))
            np.testing.assert_array_equal(np.flatnonzero(paid), np.arange(32, 64))
            bill = audit.charge(t, paid, snapshots, trace['updates'], 40)
            self.assertEqual(bill, dict(first=127, second=1, snapshots=1, monitor=4096,
                targets=128*(128+64+32), switches=2, served_bytes=80, workspace_bytes=80))
            for field, index in [('checks', (96, 10)), ('online', (63, 127, 1)),
                                 ('online', (64, 127, 1)), ('updates', 65)]:
                bad = deepcopy(trace)
                bad[field][index] = -1 if index == (64, 127, 1) else 1
                with self.assertRaises(AssertionError):
                    audit.audit_trace('Progress', bad)

    def test_plain_keeps_monitoring_without_promoting(self):
        trace = blank(384)
        trace['online'][288:320, 32:, 0] = 1
        trace['online'][32:64, :32, 0] = 10
        due = np.arange(384) % 64 >= 32
        trace['checks'][due] = .04
        with patch.object(audit, 'END', 384):
            t, alerts, snapshots, paid = audit.audit_trace('Monitor', trace)
            self.assertEqual((t, alerts), (None, dict(Loss=320, Progress=64)))
            self.assertEqual(len(snapshots), 6)
            np.testing.assert_array_equal(due, paid)
            bill = audit.charge(t, paid, snapshots, trace['updates'], 3)
            self.assertEqual((bill['served_bytes'], bill['workspace_bytes']), (3, 6))
            self.assertEqual(bill['targets'], 128*(384+192))
            trace['checks'][352:] = -1
            with self.assertRaises(AssertionError):
                audit.audit_trace('Monitor', trace)
            trace['checks'][:] = -1
            trace['online'][320:, :, 1] = 0
            t, alerts, snapshots, paid = audit.audit_trace('Loss', trace)
            self.assertEqual((t, alerts), (320, dict(Loss=320)))
            self.assertFalse(paid.any())

    def test_final_trigger_and_inactive_costs(self):
        trace = blank(64)
        with patch.object(audit, 'END', 64):
            for arm, active in [('Single', False), ('Loss', False), ('Progress', True)]:
                if active:
                    trace['checks'][32:] = .06
                t, alerts, snapshots, paid = audit.audit_trace(arm, trace)
                self.assertEqual(t, 64 if active else None)
                bill = audit.charge(t, paid, snapshots, trace['updates'], 5)
                self.assertEqual(bill['targets'], 128*(64+32*active))
                self.assertEqual(bill['served_bytes'], 5*(1+active))
                self.assertEqual(bill['workspace_bytes'], 5 if arm == 'Single' else 10)
            trace = blank(64)
            trace['online'][:, :, 1] = 0
            t, alerts, snapshots, paid = audit.audit_trace('Permanent', trace)
            self.assertEqual((t, snapshots), (0, ()))
            self.assertEqual(audit.charge(t, paid, snapshots, trace['updates'], 5)['targets'], 64*256)


class Recovery(unittest.TestCase):
    def test_clocks_charge_snapshot_age_and_every_write(self):
        a = (7, 'a'*64, 'b'*64)
        b = (71, 'b'*64, 'c'*64)
        c = (135, 'c'*64, 'd'*64)
        d = (136, 'd'*64, 'e'*64)
        e = (72, 'e'*64, 'f'*64)
        meta = dict(trigger=128, copies={'0': stamp(a), '64': stamp(b)})
        states = {'00000.pt': stamp(a), '00130.pt': stamp(d, e),
                  'saved.pt': stamp(b), 'moving.pt': stamp(c)}
        held = {0: np.zeros((1, 128, 1)), 130: np.zeros((1, 128, 2))}
        updates = np.r_[np.zeros(129, np.uint8), 1]

        def verify():
            return audit.clocks(a, meta, states, updates, [0, 130], (0, 64), held)
        self.assertEqual(verify()[1][128], b)
        for name, field in [('saved.pt', 'optimizers'), ('moving.pt', 'steps'), ('00130.pt', 'steps')]:
            saved = deepcopy(states[name])
            states[name][field][-1] = 73 if field == 'steps' else 'f'*64
            with self.assertRaises(AssertionError):
                verify()
            states[name] = saved
        updates[-1] = 0
        with self.assertRaises(AssertionError):
            verify()

    def test_shared_histories_end_on_first_different_input_or_write(self):
        a = dict(trigger=None, series=[{0: 'a', 3: 'b'}, {}], raw=np.zeros((5, 128, 2)),
                 checked=np.ones(5, bool), checks=np.zeros((5, 128)), updates=np.zeros(5),
                 held={0: np.zeros((1, 128, 1))})
        b = deepcopy(a)
        b['updates'][1] = 1
        b['raw'][2:, :, 0] = 1
        b['series'][0][3] = 'different'
        x = np.zeros((5, 129))
        y = x.copy()
        y[4] = 1
        data = {'Early': x, 'Plain': y}
        records = {('Early', 'Progress'): a, ('Plain', 'Monitor'): b}
        b['checks'][4] = 1
        audit.common_history(records, data)
        b['raw'][1, 1, 0] = 2
        with self.assertRaises(AssertionError):
            audit.common_history(records, data)
        b['raw'][1, 1, 0] = 0
        b['checks'][3] = 1
        with self.assertRaises(AssertionError):
            audit.common_history(records, data)

    @torch.no_grad()
    def test_fp64_replays_saved_and_moving_and_block(self):
        model = audit.Model(200, 0).eval()
        tokens = torch.arange(129)[None, :]
        logits = model(tokens[:, :-1])[0]
        score = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), tokens[:, 1:], reduction='none').numpy()[0]
        raw = np.tile(score[None, :, None], (129, 1, 2))
        stream = np.tile(tokens.numpy(), (129, 1))
        checks = np.full((129, 128), -1, np.float32)
        checks[96:128] = score
        child = {'model': model.state_dict()}

        def verify():
            audit.samples(Path('test'), 128, raw, checks, stream, None, {})
        with patch.object(audit, 'load', return_value=[child]):
            verify()
            for i, j in [(64, 0), (128, 0), (128, 1)]:
                raw[i, 0, j] += 1
                with self.assertRaises(AssertionError):
                    verify()
                raw[i, 0, j] = score[0]
            checks[127, 127] += 1
            with self.assertRaises(AssertionError):
                verify()

    def test_logical_repeat_checks_every_array(self):
        a = blank(64)
        b = deepcopy(a)
        with patch.object(audit, 'archive', side_effect=[a, b]):
            audit.same_archive('left', 'right', a)
        for k in a:
            b = deepcopy(a)
            b[k].flat[-1] += 1
            with patch.object(audit, 'archive', side_effect=[a, b]), self.assertRaises(AssertionError):
                audit.same_archive('left', 'right', a)


class Scores(unittest.TestCase):
    def test_periods_and_endpoint(self):
        flags = audit.teach.schedule()
        for name in ('Early', 'Late'):
            rows = audit.periods(name, flags)
            at = audit.OFFSETS[name]
            self.assertEqual(audit.points(name), (0, at, at+256, at+2048, at+8192, 16384))
            self.assertEqual(len(rows['play']), 2048)
            self.assertEqual(len(rows['story']), 6144)
            self.assertEqual(len(rows['return']), 8192-at)
            np.testing.assert_array_equal(rows['first'], rows['play'][:256])
            np.testing.assert_array_equal(rows['last'], rows['play'][-256:])
            np.testing.assert_array_equal(np.sort(np.r_[rows['play'], rows['story']]), rows['mix'])
        self.assertEqual(set(audit.periods('Plain', flags)), {'all'})

    def test_forecast_resets_at_suffix_and_omits_absent_backup(self):
        raw = np.zeros((3, 128, 2))
        raw[:, :32] = 999
        raw[0, :, 1] = -1
        raw[1, 32:, 1] = 1000
        raw[2, 32:, 0] = 1000
        regions = {'before': np.array([0]), 'all': np.arange(3)}
        result = audit.evaluate(raw, regions, 1, np.array([0, 0, 1]))
        self.assertIsNone(result['before']['second'])
        score = result['all']
        self.assertEqual((score['available'], score['writes']), (2, 1))
        self.assertAlmostEqual(score['pair'], 2/(3*96))
        self.assertAlmostEqual(score['second'], 500/audit.LN2)
        held = audit.evaluate(raw[:, :, :1], regions, None)
        self.assertIsNone(held['all']['writes'])
        self.assertIsNone(held['all']['second'])

    def test_timing_reference_margins_and_plain_veto(self):
        records = {}
        for arm in audit.ARMS:
            rows = {k: dict(pair=1.) for k in ('play', 'story', 'mix', 'return')}
            held = {str(n): deepcopy(rows) for n in (4052, 12244, 16384)}
            if arm == 'Single':
                held['16384']['play']['pair'] += .04
            held['4052']['play']['pair'] += .05
            records[arm] = dict(trigger=4180, cost=dict(targets=99 if arm == 'Permanent' else 98),
                                online=rows, probes=held)

        def test(quiet=None):
            return audit.gates(records, quiet or {}, 4052)
        self.assertTrue(all(test()['Loss'].values()))
        self.assertFalse(test({'Loss': 64})['Loss']['passed'])
        for t in (4052, 4181, None):
            records['Progress']['trigger'] = t
            self.assertFalse(test()['Progress']['timely'])
        records['Loss']['cost']['targets'] = 99
        self.assertTrue(test()['Loss']['passed'])
        self.assertFalse(test()['Loss']['saved'])
        records['Loss']['online']['return']['pair'] = 1.031
        self.assertFalse(test()['Loss']['permanent'] or test()['Loss']['single'])
        records['Loss']['probes']['16384']['story']['pair'] = 1.04
        self.assertFalse(test()['Loss']['story'])


if __name__ == '__main__':
    unittest.main()
