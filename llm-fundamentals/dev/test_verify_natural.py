"""F122 verifier tests with synthetic passages, forecasts and checkpoint data."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_natural as audit


class Passages(unittest.TestCase):
    def test_screen_last_window_and_accepted_only(self):
        self.assertEqual(audit.normalize("...A3Z!    bB"), b'a z bb')
        rows = [b'x'*81+b'z'*48, b'x'*48+b'v'*81, b'd'*81+b'v'*48, b'd'*129]
        starts = [0, 129, 258, 387]
        values, accepted, rejected = audit.screen(b''.join(rows), starts, {b'z'*48}, 2)
        self.assertEqual(accepted, [129, 387])
        self.assertEqual(rejected, [0, 258])
        self.assertEqual(values.tobytes(), rows[1]+rows[3])
        with self.assertRaises(AssertionError):
            audit.screen(b''.join(rows), starts, {b'z'*48}, 3)

    def test_source_masks_and_return(self):
        labels = audit.teach.schedule()
        p = audit.periods(labels)
        self.assertEqual({k: len(v) for k, v in p.items()}, {
            'mix': 8192, 'story': 6144, 'play': 2048, 'early_play': 256, 'late_play': 256,
            'first': 256, 'last': 256, 'return': 4096})
        np.testing.assert_array_equal(p['early_play'], p['play'][:256])
        np.testing.assert_array_equal(p['late_play'], p['play'][-256:])
        np.testing.assert_array_equal(p['first'], np.arange(8192, 8448))
        np.testing.assert_array_equal(p['last'], np.arange(12032, 12288))
        labels[p['play'][4]], labels[8192] = False, True
        with self.assertRaises(AssertionError):
            audit.periods(labels)

    def test_corrupted_labels_and_offsets(self):
        data = dict(train=np.arange(6, dtype=np.uint8), tests=np.zeros(2, np.uint8),
                    shakespeare=np.array([False, True]))
        info = dict(starts=[129], omitted=[0], indices=[99, 100])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/'data.npz', **data)
            (root/'data.json').write_text(json.dumps(info))
            audit.checked_data(root, data, info)
            with self.assertRaises(AssertionError):
                audit.checked_data(root, data, dict(info, starts=[258]))
            with self.assertRaises(AssertionError):
                audit.checked_data(root, dict(data, shakespeare=~data['shakespeare']), info)


class Practice(unittest.TestCase):
    def test_assignments_ties_and_lag_boundary(self):
        values = np.zeros((6, 128, 2), np.float32)
        values[0, :32, 0] = 3
        values[1, 32:, 0] = 1
        values[2, 32:, 0] = 2
        values[2, 32:, 1] = 3
        values[3, :, 1] = 5
        values[5, -1, 0] = 100
        kinds = np.array([True, False, True, False, False, False])
        cutoff = 1/audit.teach.LN2
        hard = audit.assignments('Hard', values, cutoff, kinds, None)
        np.testing.assert_array_equal(hard, [0, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(audit.assignments('Winner', values, cutoff, kinds, None), [1, 1, 0, 0, 0, 1])
        lag = audit.assignments('Lag', values, cutoff, kinds, hard)
        np.testing.assert_array_equal(lag, [0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(audit.assignments('Source', values, cutoff, kinds, hard), kinds)
        np.testing.assert_array_equal(audit.assignments('Single', values[:, :, :1], cutoff, kinds, None), [0]*6)

    def test_source_cost_suffix_and_component_scores(self):
        flags = audit.teach.schedule()
        values = np.zeros((audit.END, 128, 2), np.float32)
        values[:, :32, :] = 20
        values[flags, 32:, 0] = 1000
        values[~flags, 32:, 1] = 1000
        rows = np.zeros((1012, 128, 2), np.float32)
        rows[506:, 32:, :] = 1
        probes = {n: rows for n in audit.STEPS}
        got = audit.measure(values, probes, flags.astype(np.uint8), flags, 2*562176*12)
        self.assertEqual(got['cost'], dict(targets=3145728, bytes=13492224, first=10240, second=2048))
        for name, m in got['online'].items():
            self.assertAlmostEqual(m['pair'], 1/96)
            self.assertEqual(m['second'], {'mix': 2048, 'play': 2048, 'early_play': 256,
                                           'late_play': 256}.get(name, 0))
        self.assertEqual(got['online']['story']['core'], 0.)
        self.assertEqual(got['online']['play']['extra'], 0.)
        self.assertEqual(got['probes']['8192']['story']['pair'], 0.)
        self.assertAlmostEqual(got['probes']['12288']['play']['pair'], 1/audit.teach.LN2)

    def test_absolute_gates_and_references(self):
        def probe(play):
            return dict(story={'pair': 1.}, play={'pair': play})
        template = dict(probes={'0': probe(2), '8192': probe(1.), '12288': probe(1.)},
                        online={s: {'pair': 1.} for s in ('story', 'play', 'mix', 'return')})
        arms = {k: deepcopy(template) for k in audit.ARMS}
        for a in ('Lag', 'Single', 'Winner'):
            arms[a]['probes']['12288']['play']['pair'] = 1.03
        self.assertTrue(all(audit.gates(arms)['Hard'].values()))
        self.assertFalse(audit.gates(arms)['Winner']['targeting'])
        arms['Source']['online']['return']['pair'] = .96
        self.assertFalse(audit.gates(arms)['Hard']['source'])
        arms['Hard']['online']['mix']['pair'] = 1.04
        v = audit.gates(arms)['Hard']
        self.assertFalse(v['prefer'] or v['split'])
        self.assertTrue(v['targeting'])
        arms['Hard']['probes']['8192']['story']['pair'] = 1.04
        self.assertFalse(audit.gates(arms)['Hard']['targeting'])
        arms['Hard']['probes']['12288']['play']['pair'] = 1.031
        self.assertFalse(audit.gates(arms)['Hard']['retain'])

    def test_optimizer_and_weight_changes_follow_writes(self):
        origin = dict(steps=[10], models=['a'], optimizers=['c'])
        first = {k: v*2 for k, v in origin.items()}
        stop = dict(steps=[12, 10], models=['b', 'a'], optimizers=['d', 'c'])
        samples = {n: np.zeros((3, 128, 2)) for n in [0, 2]}
        with patch.object(audit.teach, 'STEPS', (0, 2)), patch.object(audit, 'STEPS', (0, 2)):
            def verify():
                audit.stamps(origin, np.zeros(2, np.uint8), {'0': first, '2': stop}, samples)
            verify()
            stop['models'][0] = 'a'
            with self.assertRaises(AssertionError):
                verify()
            stop['models'][0] = 'b'
            stop['optimizers'][1] = 'd'
            with self.assertRaises(AssertionError):
                verify()

    def test_repeat_recomputes_fingerprints_and_compares_arrays(self):
        w = torch.zeros(562176)
        opt = dict(param_groups=[dict(lr=1e-4, betas=(.9, .99), weight_decay=0., params=[0])],
                   state={0: dict(step=torch.tensor(1.), exp_avg=w.clone(), exp_avg_sq=w.clone())})
        children = [dict(model={'weight': w}, opt=opt, step=1)]
        self.assertEqual(audit.resident_bytes(children), 562176*12)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(audit, 'ORDERS', ('SG',)),
              patch.object(audit, 'ARMS', ('Single',)), patch.object(audit.teach, 'STEPS', (0,))):
            roots = [Path(tmp)/str(i) for i in [1, 2]]
            for root in roots:
                f = root/'SG'/'Single'
                f.mkdir(parents=True)
                np.savez(root/'data.npz', **{k: np.arange(3) for k in audit.PINS})
                for name in ('data', 'summary'):
                    (root/(name+'.json')).write_text('{}')
                for name in ('online', 'choices', 'test_00000'):
                    np.save(f/(name+'.npy'), np.zeros(2))
                torch.save(children, f/'00000.pt')
                meta = dict(arm='Single', order='SG', torch='test', source=root.name*40,
                            fingerprints={'0': audit.teach.fingerprint(children)})
                (f/'state.json').write_text(json.dumps(meta))
            audit.compare(*roots)
            np.save(f/'online.npy', np.ones(2))
            with self.assertRaises(AssertionError):
                audit.compare(*roots)
            np.save(f/'online.npy', np.zeros(2))
            opt['state'][0]['exp_avg'][0] += 1
            torch.save(children, f/'00000.pt')
            with self.assertRaises(AssertionError):
                audit.compare(*roots)


if __name__ == '__main__':
    unittest.main()
