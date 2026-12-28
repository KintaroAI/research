"""Synthetic F125 checks, including promotion in the middle of a snapshot block."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_rolling_loss as audit


def blank(n):
    online = np.zeros((n, 128, 2), np.float32)
    online[:, :, 1] = -1
    return dict(online=online, updates=np.zeros(n, np.uint8))


def stamp(*items):
    steps, models, opts = zip(*items, strict=True)
    return dict(steps=list(steps), models=list(models), optimizers=list(opts))


class Timing(unittest.TestCase):
    def test_first_strict_crossing_and_sample_variance(self):
        x = np.r_[np.tile([0., 2.], 128), np.full(32, 1.938)]
        self.assertIsNone(audit.crossings(x)['Rolling'])  # population sd would cross
        x[-32:] += .003
        self.assertEqual(audit.crossings(x), dict(Rolling=288, Loss=None))
        self.assertIsNone(audit.crossings(x[1:])['Rolling'])
        self.assertEqual(audit.crossings(np.ones(384)), dict(Rolling=None, Loss=None))
        pulse = np.zeros(512)
        pulse[320] = 1.
        self.assertEqual(audit.crossings(pulse), dict(Rolling=321, Loss=None))
        pulse[319] = 1.
        self.assertEqual(audit.crossings(pulse), dict(Rolling=320, Loss=320))

    def test_rolling_stops_immediately_and_writes_after_scoring(self):
        data = blank(384)
        raw = data['online']
        raw[300, :32, 0] = 2
        raw[320, 32:, 0] = 1
        raw[321:, :, 1] = 0
        raw[321, :32, 0] = 1
        data['updates'][321] = 1
        with patch.object(audit, 'END', 384):
            t, hits, count, copies = audit.trace('Rolling', data)
            self.assertEqual((t, hits, count, copies), (321, {'Rolling': 321}, 34, tuple(range(0, 321, 64))))
            for key, index, value in [('online', (320, 0, 1), 0), ('online', (321, 50, 1), -1),
                                      ('online', (40, 2, 0), float('nan')), ('updates', 321, 0),
                                      ('updates', 322, 1), ('updates', 320, 1)]:
                bad = deepcopy(data)
                bad[key][index] = value
                with self.assertRaises(AssertionError):
                    audit.trace('Rolling', bad)
            cost = audit.past.charge(t, np.zeros(384, bool), copies, data['updates'], 3)
            self.assertEqual(cost, dict(first=383, second=1, monitor=0, snapshots=6, targets=128*(384+63),
                                        switches=2, served_bytes=6, workspace_bytes=6))

    def test_control_continues_both_clocks_even_after_alert(self):
        data = blank(384)
        data['online'][299, -1, 0] = 10
        with patch.object(audit, 'END', 384):
            t, hits, count, copies = audit.trace('Monitor', data)
            self.assertIsNone(t)
            self.assertEqual(hits, {'Rolling': 300, 'Loss': 320})
            self.assertEqual((count, len(copies)), (99, 6))
            with self.assertRaises(AssertionError):
                audit.trace('Loss', data)
            data['online'][320:, :, 1] = 0
            self.assertEqual(audit.trace('Loss', data), (320, {'Loss': 320}, 1, tuple(range(0, 320, 64))))
        self.assertEqual(audit.check_count('Loss', 16384), 252)
        self.assertEqual(audit.check_count('Rolling', 16384), 16097)

    def test_last_passage_promotion_charges_storage_only(self):
        data = blank(320)
        data['online'][-1, 100, 0] = 10
        with patch.object(audit, 'END', 320):
            for arm, expected in [('Single', None), ('Loss', 320), ('Rolling', 320)]:
                t, _, _, snapshots = audit.trace(arm, data)
                self.assertEqual(t, expected)
                bill = audit.past.charge(t, np.zeros(320, bool), snapshots, data['updates'], 4)
                self.assertEqual(bill['targets'], 320*128)
                self.assertEqual(bill['served_bytes'], 4 if arm == 'Single' else 8)
            data['online'][:, :, 1] = data['online'][:, :, 0]
            self.assertEqual(audit.trace('Permanent', data), (0, {}, 0, ()))


class State(unittest.TestCase):
    def test_guard_block_boundaries_and_recover_clock(self):
        self.assertEqual([audit.backup(n) for n in (4095, 4096, 4097)], [4032, 4032, 4096])

        def record(n):
            return n+5, f'{n:064x}', f'{n+1:064x}'

        copies = tuple(range(0, 321, 64))
        meta = dict(trigger=321, copies={str(n): stamp(record(n)) for n in copies})
        moved = (326, 'e'*64, 'f'*64)
        states = {'00000.pt': stamp(record(0)), '00323.pt': stamp(record(322), moved),
                  'saved.pt': stamp(record(320)), 'moving.pt': stamp(record(321))}
        writes = np.zeros(323, np.uint8)
        writes[321] = 1
        held = {0: np.zeros((4, 128, 1)), 323: np.zeros((4, 128, 2))}

        def check():
            return audit.clocks(record(0), meta, states, writes, copies, held)

        self.assertEqual(check()[1][321], record(320))
        for key, part, value in [('saved.pt', 'models', '7'*64), ('saved.pt', 'optimizers', '4'*64),
                                 ('moving.pt', 'steps', 325), ('00323.pt', 'steps', 325)]:
            backup = deepcopy(states[key])
            states[key][part][-1] = value
            with self.assertRaises(AssertionError):
                check()
            states[key] = backup
        writes[321] = 0
        with self.assertRaises(AssertionError):
            check()

    @torch.inference_mode()
    def test_fp64_uses_actual_backup_row_and_first_joint_forecast(self):
        net = audit.Model(200, 0).eval()
        row = torch.arange(129)[None]
        logits = net(row[:, :-1])[0]
        score = torch.nn.functional.cross_entropy(logits.transpose(1, 2), row[:, 1:], reduction='none').numpy()
        raw = np.tile(score[:, :, None], (322, 1, 2))
        rows = np.tile(row.numpy(), (322, 1))
        with patch.object(audit, 'load', return_value=[{'model': net.state_dict()}]):
            def check():
                audit.samples(Path('example'), 321, raw, rows, None, {})
            check()
            for t, j in [(320, 0), (321, 0), (321, 1)]:
                raw[t, -1, j] += 1
                with self.assertRaises(AssertionError):
                    check()
                raw[t, -1, j] = score[0, -1]

    def test_logical_repeat_compares_promoted_weights_and_updates(self):
        fake = {'arm': 'Rolling', 'source': '0'*40, 'torch': 'demo'}
        with (TemporaryDirectory() as tmp, patch.object(audit, 'ORDERS', ('SG',)),
              patch.object(audit, 'OFFSETS', {'Early': 4052})):
            roots = [Path(tmp)/str(i) for i in (1, 2)]
            for root in roots:
                folder = root/'SG'/'Early'/'Rolling'
                folder.mkdir(parents=True)
                np.savez(root/'data.npz', **{k: np.ones(1) for k in audit.FIELDS})
                for k in ('summary', 'data'):
                    (root/(k+'.json')).write_text(json.dumps({}))
                np.savez(folder/'trace.npz', **blank(2))
                np.save(folder/'test_00000.npy', np.ones(3))

            def states(marker):
                return deepcopy(fake), {'saved.pt': stamp((5, 'a'*64, marker*64))}

            with patch.object(audit, 'manifest', side_effect=[states('b'), states('b')]):
                audit.compare(*roots)
            with (patch.object(audit, 'manifest', side_effect=[states('b'), states('c')]),
                  self.assertRaises(AssertionError)):
                audit.compare(*roots)
            bad = blank(2)
            bad['updates'][1] = 1
            np.savez(folder/'trace.npz', **bad)
            with (patch.object(audit, 'manifest', side_effect=[states('b'), states('b')]),
                  self.assertRaises(AssertionError)):
                audit.compare(*roots)


class Comparison(unittest.TestCase):
    def test_shuffle_same_rows_flags_and_four_phases(self):
        old = np.arange(16384).reshape(-1, 1)
        flags = audit.teach.schedule()
        plain = old.copy()
        plain[4052+np.flatnonzero(flags)] += 20000
        result = audit.rearrange(dict(Early=old, Plain=plain, shakespeare=flags))
        fresh = result['Fresh'].ravel()
        idx = audit.periods('Fresh', result['fresh_labels'])
        np.testing.assert_array_equal(fresh[:4068], np.r_[0:4052, 16340:16356])
        np.testing.assert_array_equal(fresh[12260:], np.r_[12244:16340, 16356:16384])
        np.testing.assert_array_equal(np.sort(fresh[idx['play']]), 4052+np.flatnonzero(flags))
        self.assertEqual((len(idx['story']), len(idx['return'])), (6144, 4124))
        np.testing.assert_array_equal(idx['first'], idx['play'][:256])
        np.testing.assert_array_equal(idx['last'], idx['play'][-256:])
        self.assertEqual(audit.points('Fresh'), (0, 4068, 4324, 6116, 12260, 16384))

    def test_rolling_primary_must_match_through_first_changed_write(self):
        a = dict(raw=np.zeros((6, 128, 2)), checked=np.zeros(6, bool), trigger=None, held={},
                 updates=np.zeros(6), series=[{0: 'first', 5: 'later'}, {}])
        b = deepcopy(a)
        b['trigger'] = 2
        b['updates'][4] = 1
        b['raw'][2:, :, 1] = 2
        b['raw'][5, :, 0] = 3
        b['series'][0][5] = 'changed'
        records = {('Fresh', 'Single'): a, ('Fresh', 'Rolling'): b}
        rows = {'Fresh': np.zeros((6, 129))}
        audit.past.common_history(records, rows)
        b['raw'][4, -1, 0] = 4
        with self.assertRaises(AssertionError):
            audit.past.common_history(records, rows)

    def test_timing_veto_acquisition_savings_and_live_controls(self):
        scores = {}
        for arm in audit.ARMS:
            live = {k: dict(pair=1.) for k in ('mix', 'story', 'play', 'return')}
            probes = {str(t): deepcopy(live) for t in (4068, 12260, 16384)}
            probes['4068']['play']['pair'] += .05
            if arm == 'Single':
                probes['16384']['play']['pair'] += .04
            scores[arm] = dict(trigger=4196, probes=probes, online=live, cost=dict(targets=9+(arm=='Permanent')))
        quiet = dict(Rolling=None, Loss=None)

        def test():
            return audit.decisions(scores, quiet, 4068)['Rolling']

        self.assertTrue(all(test().values()))
        quiet['Rolling'] = 810
        self.assertFalse(test()['timely'])
        self.assertTrue(audit.decisions(scores, quiet, 4068)['Loss']['passed'])
        quiet['Rolling'] = None
        group = scores['Rolling']
        for t in (None, 4068, 4197):
            group['trigger'] = t
            self.assertFalse(test()['timely'])
        group['trigger'] = 4069
        group['cost']['targets'] = 10
        self.assertTrue(test()['passed'])
        self.assertFalse(test()['saved'])
        for window in group['online'].values():
            window['pair'] += .031
            self.assertFalse(test()['single'] or test()['permanent'])
            window['pair'] = 1.
        group['probes']['12260']['play']['pair'] += .021
        self.assertFalse(test()['acquire'])
        group['probes']['12260']['play']['pair'] = .96
        self.assertFalse(test()['retain'])


if __name__ == '__main__':
    unittest.main()
