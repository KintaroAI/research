"""Synthetic F121 audit checks. No experiment, GPU or external archive needed."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_teach as review


class History(unittest.TestCase):
    def test_hidden_alternatives_and_last_window(self):
        # Row 0 collides only on the last possible fragment of its
        # unobserved swapped reversal. Row 2 repeats row 1 across forms.
        a = [b'x'*129, b'qr'*64+b'q', b'y'*129, b'a'*129]
        b = [b'i'*81+b'r'*48, b'p'*129, b'qs'*64+b'q', b'rs'*64+b'r']
        chosen, skipped, data = review.select_rows(a, b, 0, {b's'*48}, [False, True])
        self.assertEqual(chosen, [1, 3])
        self.assertEqual(skipped, [0, 2])
        self.assertEqual(data.dtype, np.uint8)
        self.assertEqual(data.tobytes(), b'qs'*64+b'q'+b'sr'*64+b's')

    def test_schedule_and_periods(self):
        x = review.schedule()
        pieces = review.periods(x)
        ids = np.arange(review.END)
        selected = {k: ids[v] for k, v in pieces.items()}
        self.assertEqual({k: len(v) for k, v in selected.items()}, {
            'mix': 8192, 'ordinary': 6144, 'reversed': 2048, 'first': 256, 'last': 256,
            'return': 4096, 'early_reversed': 256, 'late_reversed': 256})
        self.assertTrue(x[selected['reversed']].all())
        self.assertFalse(x[selected['ordinary']].any())
        np.testing.assert_array_equal(selected['first'], np.arange(8192, 8448))
        np.testing.assert_array_equal(selected['last'], np.arange(12032, 12288))
        np.testing.assert_array_equal(selected['late_reversed'], selected['reversed'][-256:])
        bad = x.copy()
        bad[selected['reversed'][0]] = False
        bad[-1] = True
        with self.assertRaises(AssertionError):
            review.periods(bad)

    def test_choice_clocks(self):
        raw = np.zeros((5, 128, 2), np.float32)
        raw[0, :32, 0] = 5
        raw[1, 32:, 0] = 1
        raw[2, 32:, 0] = 2
        raw[2, 32:, 1] = 3
        raw[3, 127, 1] = 1
        raw[4, 127, 0] = 192
        cutoff = 1/review.LN2
        hard = review.assignments('Hard', raw, cutoff)
        np.testing.assert_array_equal(hard, [0, 0, 1, 0, 1])
        np.testing.assert_array_equal(review.assignments('Lag', raw, cutoff, hard), [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(review.assignments('Winner', raw, cutoff), [1, 1, 0, 0, 1])
        np.testing.assert_array_equal(review.assignments('Single', raw[:, :, :1], cutoff), [0]*5)

    def test_clocks_and_untouched_copies(self):
        a = dict(steps=[8], models=['a'], optimizers=['c'])
        start = {k: v*2 for k, v in a.items()}
        mid = dict(steps=[10, 8], models=['b', 'a'], optimizers=['d', 'c'])
        stamps = {'0': start, '2': mid}
        probe = np.zeros((1, 128, 2), dtype=np.float32)
        held = {0: probe, 2: probe.copy()}
        with patch.object(review, 'STEPS', (0, 2)):
            def check():
                review.clocks(a, np.array([0, 0]), stamps, 2, held)
            check()
            mid['steps'][0] += 1
            with self.assertRaises(AssertionError):
                check()
            mid['steps'][0] -= 1
            mid['optimizers'][1] = 'd'
            with self.assertRaises(AssertionError):
                check()
            mid['optimizers'][1] = 'c'
            held[2][0, 31, 1] += 1
            with self.assertRaises(AssertionError):
                check()

    def test_shared_prefix_ends_after_first_different_forecast(self):
        a = dict(updates=np.array([1, 0, 1]), raw=np.ones((3, 128)),
                 stamps={0: 'a', 1: 'b', 2: 'c'}, probes={k: np.zeros((2, 4)) for k in range(3)})
        b = deepcopy(a)
        b['updates'][1] = 1
        b['raw'][2] *= 2
        b['probes'][2][0, 0] += 1
        b['stamps'][2] = 'd'
        review.common_history({'first': a, 'second': b})
        b['raw'][1, -1] += 1
        with self.assertRaises(AssertionError):
            review.common_history({'first': a, 'second': b})


class Evaluation(unittest.TestCase):
    def test_adaptive_forecast_resets_and_ignores_prefix(self):
        x = np.zeros((3, 128, 2))
        x[0, :, 0] = 1e3
        x[1, :, 1] = 1e3
        x[2, 32:80, 0] = x[2, 80:, 1] = 1
        result, _ = review.forecasts(x)
        np.testing.assert_allclose(result, [1/96, 1/96, .5/review.LN2], rtol=1e-12)
        x[:, :32] = 100
        scores = review.measurements(x, {'test': slice(None)})['test']
        self.assertAlmostEqual(scores['pair'], result.mean())
        self.assertIsNone(scores['second'])
        first = review.measurements(x[:, :, :1], {'first': slice(1, 2)}, np.zeros(3))['first']
        self.assertEqual(first, dict(n=1, pair=0., core=0., extra=None, second=0))

    def test_gates_and_ties(self):
        def probe(back):
            return dict(ordinary={'pair': 1.}, reversed={'pair': back})
        record = dict(probes={'0': probe(2.), '8192': probe(1.), '12288': probe(1.)},
                      online={k: {'pair': 1.} for k in ('ordinary', 'reversed', 'mix', 'return')})
        arms = {k: deepcopy(record) for k in review.ARMS}
        votes = review.gates(arms)
        self.assertTrue(votes['passed'])
        self.assertFalse(votes['prefer'] or votes['targeting'])
        arms['Winner']['online']['reversed']['pair'] = 1.03
        arms['Lag']['probes']['12288']['reversed']['pair'] = 1.03
        self.assertTrue(all(review.gates(arms).values()))
        arms['Hard']['online']['ordinary']['pair'] = 1.031
        votes = review.gates(arms)
        self.assertFalse(votes['online'] or votes['passed'] or votes['prefer'])
        self.assertTrue(votes['targeting'])
        arms['Hard']['probes']['8192']['ordinary']['pair'] = 1.04
        self.assertFalse(review.gates(arms)['ordinary'])
        arms['Hard']['probes']['12288']['reversed']['pair'] = 1.04
        self.assertFalse(review.gates(arms)['retain'])

    def test_checked_archive_rejects_changed_arrays(self):
        with TemporaryDirectory() as tmp:
            a, b = [Path(tmp)/v for v in ('a', 'b')]
            values = dict(train=np.arange(5), tests=np.arange(4), reverse=np.ones(5, bool))
            for folder in [a, b]:
                folder.mkdir()
                (folder/'data.json').write_text('{}')
            np.savez(a/'data.npz', **values)
            np.savez_compressed(b/'data.npz', **values)
            review.same_data(a, b)
            values['train'][0] += 1
            np.savez(b/'data.npz', **values)
            with self.assertRaises(AssertionError):
                review.same_data(a, b)

    @torch.no_grad()
    def test_replay_both_probe_types_and_next_online_row(self):
        net = review.Model(200, 0).eval()
        rows = np.random.default_rng(123).integers(97, 123, size=(13, 129), dtype=np.uint8)
        x = torch.tensor(rows, dtype=torch.long)
        logits = net(x[:, :-1])[0]
        scores = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), x[:, 1:], reduction='none').numpy()
        tests = np.tile(rows[1], (1012, 1))
        expected = np.zeros((1012, 128, 1), dtype=np.float32)
        i = [0, 31, 32, 141, 255, 505]
        ids = i+[v+506 for v in i]
        tests[ids] = rows[1:]
        expected[ids, :, 0] = scores[1:]
        with TemporaryDirectory() as tmp, patch.object(review, 'STEPS', (0,)):
            folder = Path(tmp)
            torch.save([{'model': net.state_dict()}], folder/'00000.pt')

            def replay():
                review.samples(folder, rows[:1], tests, scores[:1, :, None], {0: expected})
            replay()
            expected[1011, 127, 0] += 1
            with self.assertRaises(AssertionError):
                replay()
            expected[1011, 127, 0] -= 1
            scores[0, 0] += 1
            with self.assertRaises(AssertionError):
                replay()

    def test_shared_storage_across_identical_copies(self):
        record = dict(model={'w': torch.ones(8)}, opt={'state': {0: {'exp_avg': torch.zeros(8)}}})
        clone = deepcopy(record)
        review.separate([record, clone])
        clone['opt']['state'][0]['exp_avg'] = record['opt']['state'][0]['exp_avg'][1:]
        with self.assertRaises(AssertionError):
            review.separate([record, clone])

    def test_recheck_logical_checkpoint(self):
        # Use arbitrary tensors in AdamW's state layout. Mutating one
        # optimizer moment must break the check even with an intact clock.
        weights = torch.zeros(562176)
        entry = dict(step=torch.tensor(1.), exp_avg=weights.clone(), exp_avg_sq=weights.clone())
        opt = dict(param_groups=[dict(lr=1e-4, betas=(.9, .99), weight_decay=0., params=[0])],
                   state={0: entry})
        children = [dict(model={'w': weights}, opt=opt, step=1)]
        with TemporaryDirectory() as tmp, patch.object(review, 'STEPS', (0,)):
            folder = Path(tmp)
            for f in ('online.npy', 'test_00000.npy', 'choices.npy'):
                (folder/f).touch()
            torch.save(children, folder/'00000.pt')
            state = dict(order='GS', arm='Single', source='0'*40, torch='test',
                         fingerprints={'0': review.fingerprint(children)})
            (folder/'state.json').write_text(json.dumps(state))
            self.assertEqual(review.marks(folder, 'GS', 'Single'), state)
            entry['exp_avg'][0] = 1.
            torch.save(children, folder/'00000.pt')
            with self.assertRaises(AssertionError):
                review.marks(folder, 'GS', 'Single')


if __name__ == '__main__':
    unittest.main()
