"""Synthetic F119 audit checks. No learner, device or experiment files required."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import verify_progress as v


class ProgressAudit(unittest.TestCase):
    def test_reverse_whole_words_before_slicing(self):
        text = 'A-B   AbCdEf! ' + 'q '*60 + 'uvwxyz'
        direct, reverse = v.story_rows(text, 7)
        self.assertEqual(direct, b'def '+b'q '*60+b'uvwxy')
        self.assertEqual(reverse, b'cba '+b'q '*60+b'zyxwv')

    def test_boundary_overlap_and_old_probe(self):
        practice = [[b'g'*81+b'x'*48]]
        paired = [[b'x'*47+b'y'*82, b'x'*48+b'y'*81], [b'z'*129, b't'*129]]
        self.assertEqual(v.conflicts(practice, [b'w'*129], paired), ({1}, 1))
        with self.assertRaises(AssertionError):
            v.conflicts(practice, [b'g'*48+b'w'*81], paired)
        self.assertEqual(len(v.PAIRED), 506)
        self.assertFalse(v.OMIT.intersection(v.PAIRED))
        self.assertEqual([v.PROBES[k] for k in ('H', 'changed')],
                         [slice(2560, 3066), slice(3066, 3572)])

    def test_first_completed_trial_and_stop(self):
        x = np.ones((192, 128), np.float32)
        y = np.ones((3, 32, 128), np.float32)
        y[:, :, :32] = 5
        x[64:96] = 0  # the first 32 rows in the block are irrelevant
        y[:, :, 32:] += .029*v.LN2
        self.assertIsNone(v.trigger(x, y))
        with self.assertRaises(AssertionError):
            v.trigger(x, y[:2])
        y[1:, :, 32:] += .002*v.LN2
        self.assertEqual(v.trigger(x, y[:2]), 128)
        self.assertEqual(v.trigger(x, y, exhaust=True), 128)
        with self.assertRaises(AssertionError):
            v.trigger(x, y)
        y[1, 0, 0] = np.nan
        with self.assertRaises(AssertionError):
            v.trigger(x, y[:2])

    def test_access_reset_assignment_and_no_bank(self):
        moving = np.full((4, 128), 2*v.LN2)
        original = moving/2
        saved = moving[1:].copy()
        saved[0, :32] = 0  # beats moving on the prefix alone
        saved[1] = 0
        groups = {i: slice(i, i+1) for i in range(4)}
        r, actions = v.replay('Winner', original, moving, saved, groups)
        self.assertIsNone(r[0]['saved'])
        self.assertAlmostEqual(r[0]['pair'], 2.)
        self.assertAlmostEqual(r[0]['bank'], 1+1/96)
        self.assertAlmostEqual(r[1]['pair'], 2.)
        self.assertAlmostEqual(r[2]['pair'], 1/96)
        self.assertAlmostEqual(r[2]['bank'], np.log2(3)/96)
        self.assertAlmostEqual(r[3]['pair'], 2.)
        np.testing.assert_array_equal(actions, [[1, 0], [0, 1], [0, 1], [1, 0]])
        always, move_only = v.replay('Always', original, moving, saved, groups)
        self.assertEqual(always, r)
        self.assertTrue(move_only[:, 0].all() and not move_only[:, 1].any())

    def test_no_within_passage_oracle(self):
        x = np.zeros((1, 128))
        y = x.copy()
        x[:, 32:80] = 2*v.LN2
        y[:, 80:] = 2*v.LN2
        scores, _ = v.replay('Winner', x, x, y, {'one': slice(None)})
        self.assertAlmostEqual(scores['one']['pair'], 1)
        self.assertAlmostEqual(scores['one']['bank'], 1)

    def test_costs_include_discarded_trials(self):
        mask = np.ones((192, 4), bool)
        mask[:64, :2] = False
        updates = np.zeros((192, 2), bool)
        updates[:, 0] = True
        body = 4*v.wake.SIZE
        quiet = v.costs('Winner', mask, None, updates)
        self.assertEqual(quiet['targets'], 128*(192+96))
        self.assertEqual(quiet['snapshots'], 3)
        self.assertEqual(quiet['extra_for_bank'], 32*(64*2+128*4)+96*192)
        self.assertEqual((quiet['active_bytes'], quiet['peak_bytes']), (3*body, 6*body))
        store = v.costs('Store', mask, 0, updates)
        self.assertEqual((store['targets'], store['snapshots']), (256*192, 1))
        self.assertEqual((store['active_bytes'], store['peak_bytes']), (4*body, 4*body))
        self.assertEqual(v.costs('None', mask, None, updates)['targets'], 128*192)
        updates[128] = (0, 1)
        early = v.costs('Winner', mask, 128, updates)
        self.assertEqual(early['targets'], 128*(192+64+64))
        self.assertEqual((early['saved_updates'], early['moving_updates']), (1, 191))
        with self.assertRaises(AssertionError):
            v.costs('Winner', mask, None, updates)

    def test_trajectory_splice_and_probes(self):
        groups = {'H': slice(2), 'changed': slice(2, 4)}
        x = np.ones((320, 128))*v.LN2
        h = x[:4]
        state = dict(case='Early', alarm=128, snapshot=64)
        train = dict(mask=np.ones((322, 4), bool), moving=3*x, saved_64=4*x)
        held = {f'moving_{n}': 3*h for n in (64, 192, 320)}
        held['saved_64'] = 4*h
        raw = {n: np.stack((2*h, h), axis=-1) for n in (192, 320)}
        raw[None] = np.stack((2*x[128:], x[128:]), axis=-1)
        with patch.multiple(v, END=320, HISTORY=2, DURATION=128, OFFSETS={'Early': 64},
                            PROBES=groups), patch.object(v.wake, 'DURATION', 128):
            a, writes = v.measure('Winner', state, train, held, raw, x, h)
            b, _ = v.measure('Always', state, train, held, {}, x, h)
        self.assertEqual(a['online']['first']['available'], 0)
        self.assertEqual(a['online']['last']['wins'], 64)
        self.assertEqual(a['online']['change']['available'], 64)
        self.assertEqual(a['online']['back']['wins'], 128)
        self.assertEqual(a['cost']['saved_updates'], 192)
        self.assertTrue(writes[:128, 0].all() and writes[128:, 1].all())
        self.assertEqual(a['probes']['64'], b['probes']['64'])
        self.assertIsNone(a['probes']['64']['H']['saved'])
        self.assertAlmostEqual(a['probes']['192']['H']['saved'], 1)
        self.assertAlmostEqual(b['probes']['192']['H']['saved'], 4)

    def test_aligned_copy_and_prefix_of_shared_forecasts(self):
        raw = {None: np.zeros((4, 128, 2))}
        train = {'moving': np.zeros((132, 128)), 'saved_64': np.zeros((132, 128))}
        actions = np.zeros((132, 2), bool)
        actions[:, 0] = True
        actions[-2:] = (0, 1)
        state = dict(alarm=128, snapshot=64, code={})
        args = (Path('example'), state, state, raw, None, None, actions, train, {})
        with patch.object(v.wake, 'pair_stamp') as initial, patch.object(v.wake, 'check_arm'):
            raw[None][-1, :, :] = 3  # writes have already diverged
            v.check_winner(*args)
            self.assertEqual(initial.call_args.args[1]['kept']['Recent'], 64)
            for j in (0, 1):
                raw[None][-2, :, j] = 3  # the first differing write has yet to happen
                with self.assertRaises(AssertionError):
                    v.check_winner(*args)
                raw[None][-2, :, j] = 0
            state['snapshot'] = 128
            with self.assertRaises(AssertionError):
                v.check_winner(*args)

    def test_gate_margins_and_outside_window(self):
        lo = 276
        mid = lo+v.DURATION
        probe = {k: dict(pair=1., bank=1., original=1.) for k in v.PROBES}
        arm = dict(probes={str(n): deepcopy(probe) for n in (lo, mid, v.END)},
                   online={k: dict(pair=1.) for k in ('change', 'return', 'back')})
        arm['probes'][str(lo)]['changed']['pair'] = 1.2
        arms = {key: deepcopy(arm) for key in ('Winner', 'Always', 'Store', 'None')}
        arms['None']['probes'][str(mid)]['H']['pair'] = 1.2
        arms['Always']['probes'][str(v.END)]['changed']['pair'] = 1.2
        self.assertTrue(all(v.gates(arms, lo+128, lo).values()))
        self.assertFalse(v.gates(arms, lo+129, lo)['timely'])
        self.assertFalse(v.gates(arms, None, lo)['passed'])
        self.assertFalse(v.in_window(lo, lo))
        self.assertTrue(v.in_window(mid, lo))
        self.assertFalse(v.in_window(mid+1, lo))
        arms['None']['probes'][str(mid)]['H']['pair'] = 1.03
        arms['Winner']['probes'][str(mid)]['S']['bank'] = 1.04
        check = v.gates(arms, 320, lo)
        self.assertTrue(check['passed'])
        self.assertFalse(check['protect'] or check['old'])
        arms['Winner']['online']['return']['pair'] = 1.04
        self.assertFalse(v.gates(arms, 320, lo)['passed'])
        del arms['Winner']
        self.assertIsNone(v.gates(arms, mid+1, lo)['old'])

    def test_exact_reproduction_and_field_checks(self):
        x = {'raw': np.array([0.], np.float32)}
        v.same_arrays(x, deepcopy(x), 'equal')
        for bad in ({}, {'raw': np.array([-0.], np.float32)}, {'raw': np.array([0.])}):
            with self.assertRaises(AssertionError):
                v.same_arrays(x, bad, 'changed')
        for bad in ({'count': True}, {'count': 1, 'extra': 2}, {}):
            with self.assertRaises(AssertionError):
                v.exact_fields(bad, {'count': 1}, 'summary')

    def test_repeat_rehashes_checkpoint_and_optimizer(self):
        mark = dict(steps=[102, 38], models=['moving', 'saved'], optimizers=['a', 'b'])
        state = dict(order='SG', case='Early', arm='Winner', alarm=320, snapshot=256,
                     source='0'*40, fingerprints={'320': mark})

        def compare(other, actual):
            with patch.object(Path, 'glob', return_value=[Path('00320.pt')]), \
                    patch.object(v, 'read', side_effect=deepcopy([state, other])), \
                    patch.object(v, 'load', return_value=[]), \
                    patch.object(v, 'fingerprint', side_effect=[mark, actual]):
                v.same_state(Path('run'), Path('repeat'), 'SG', 'Early', 'Winner')

        second = dict(state, source='f'*40)
        compare(second, mark)
        with self.assertRaises(AssertionError):
            compare(dict(second, snapshot=320), mark)
        with self.assertRaises(AssertionError):
            compare(second, dict(mark, optimizers=['a', 'z']))
        with self.assertRaises(AssertionError):
            compare(second, dict(mark, steps=[102, 39]))


if __name__ == '__main__':
    unittest.main()
