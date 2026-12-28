"""Synthetic F124 verifier tests. No training or fitted checkpoint required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_private_style as audit


def parent():
    # Distinct values also detect accidentally retaining Adam slots by position.
    weights, states = {}, {}
    for i, (k, shape) in enumerate(audit.shapes().items()):
        p = torch.full(shape, float(i+1))
        weights[k] = p
        states[i] = dict(step=torch.tensor(35.), exp_avg=-p, exp_avg_sq=p*p)
    group = dict(audit.ADAM, params=list(states))
    return dict(model=weights, opt=dict(param_groups=[group], state=states), step=35)


def children(full, arm):
    keys = audit.names(arm)
    pair = []
    for _ in range(2):
        weights = {k: (p.clone() if k in keys else p.detach()) for k, p in full['model'].items()}
        slots = {i: deepcopy(full['opt']['state'][list(weights).index(k)]) for i, k in enumerate(keys)}
        group = dict(audit.ADAM, params=list(slots))
        pair.append(dict(model=weights, opt=dict(param_groups=[group], state=slots), step=35))
    return pair


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.full = parent()

    def test_actual_private_storage_and_clock_exclusion(self):
        for arm, n in zip(audit.ARMS, (18, 4, 10, 8, 10, 6, 10), strict=True):
            with self.subTest(arm=arm):
                self.assertEqual(len(audit.names(arm)), n)
                stamp, cost = audit.snapshot(children(self.full, arm), arm, self.full)
                p = audit.PRIVATE[arm]
                self.assertEqual(cost, dict(private=p, moments=4*p, weights=562176+p, bytes=4*(562176+5*p)))
                self.assertEqual(stamp['steps'], [35, 35])
                self.assertEqual(stamp['models'][0], stamp['models'][1])
                self.assertEqual(stamp['optimizers'][0], stamp['optimizers'][1])
        self.assertIn('mid.ff.up.weight', audit.names('Feedforward'))
        self.assertNotIn('pos', audit.names('Attention'))

    def test_duplicate_frozen_weight_and_shared_mutable_state(self):
        for bad in ('duplicated', 'trainable', 'moment', 'clock', 'weight_as_moment'):
            pair = children(self.full, 'Interface')
            left, right = pair
            model = right['model']
            state = right['opt']['state'][0]
            if bad == 'duplicated':
                model['first.ln.weight'] = model['first.ln.weight'].clone()
            elif bad == 'trainable':
                model['pos'] = left['model']['pos']
            elif bad == 'weight_as_moment':
                state['exp_avg'] = model['pos']
            else:
                key = 'step' if bad == 'clock' else 'exp_avg_sq'
                state[key] = left['opt']['state'][0][key]
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                audit.snapshot(pair, 'Interface', self.full)

    def test_inherited_moments_weights_and_hyperparameters(self):
        for bad in ('position', 'rate', 'missing', 'clock', 'negative', 'infinite', 'weight'):
            pair = children(self.full, 'Vectors')
            opt = pair[1]['opt']
            slot = opt['state'][0]
            if bad == 'position':
                slot['exp_avg'] = opt['state'][1]['exp_avg'].clone()
            elif bad == 'rate':
                opt['param_groups'][0]['lr'] = .001
            elif bad == 'missing':
                del opt['state'][0]
            elif bad == 'clock':
                slot['step'] += 1
            elif bad == 'negative':
                slot['exp_avg_sq'][0] = -1
            elif bad == 'infinite':
                slot['exp_avg'][0] = float('inf')
            else:
                pair[1]['model']['norm.bias'][0] += 1
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                audit.snapshot(pair, 'Vectors', self.full)

    def test_compare_hashes_checkpoint_tensors_and_rejects_refingerprinted_freeze(self):
        pair = children(self.full, 'Interface')
        stamp, counts = audit.snapshot(pair, 'Interface')
        meta = dict(order='SG', arm='Interface', keys=audit.names('Interface'), torch='test', counts=counts,
                    fingerprints={'0': stamp, '2': stamp})
        with (TemporaryDirectory() as tmp, patch.object(audit, 'ORDERS', ('SG',)),
              patch.object(audit, 'ARMS', ('Interface',)), patch.object(audit, 'STEPS', (0, 2))):
            roots = [Path(tmp)/str(i) for i in (1, 2)]
            for root in roots:
                folder = root/'SG'/'Interface'
                folder.mkdir(parents=True)
                (root/'summary.json').write_text('{}')
                for n in (0, 2):
                    torch.save(pair, folder/f'{n:05}.pt')
                    np.save(folder/f'test_{n:05}.npy', np.zeros(2))
                for name in ('choices', 'online'):
                    np.save(folder/(name+'.npy'), np.zeros(2))
                manifest = dict(meta, source=root.name*40)
                (folder/'state.json').write_text(json.dumps(manifest))
            audit.compare(*roots)
            np.save(folder/'choices.npy', np.ones(2))
            with self.assertRaises(AssertionError):
                audit.compare(*roots)
            np.save(folder/'choices.npy', np.zeros(2))
            pair[0]['opt']['state'][0]['exp_avg'][0, 0] += 1
            torch.save(pair, folder/'00002.pt')
            with self.assertRaises(AssertionError):
                audit.compare(*roots)
            pair = children(parent(), 'Interface')
            pair[0]['model']['mid.ln.bias'][0] += 1
            torch.save(pair, folder/'00002.pt')
            manifest['fingerprints']['2'] = audit.snapshot(pair, 'Interface')[0]
            (folder/'state.json').write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError):
                audit.checkpoints(folder, 'SG', 'Interface')


class Decisions(unittest.TestCase):
    def test_opening_history_and_assignment(self):
        raw = np.zeros((5, 128, 2), np.float32)
        writes = np.array([0, 0, 1, 1, 0], np.uint8)
        probes = {0: np.ones((3, 128, 2), np.float32)}
        ref = raw.copy(), probes[0].copy(), writes.copy()
        raw[1, 0, 0] = 1
        raw[3, 0, 1] = 1
        audit.assigned(raw, probes, writes, ref)
        with self.assertRaises(AssertionError):
            audit.assigned(raw, probes, writes[::-1], ref)
        raw[2, 0, 1] = 1
        with self.assertRaises(AssertionError):
            audit.assigned(raw, probes, writes, ref)

    def test_write_clocks_and_inactive_reader(self):
        raw = np.zeros((2, 128, 2), np.float32)
        writes = np.zeros(2, np.uint8)
        probes = {n: np.ones((3, 128, 2), np.float32) for n in (0, 2)}
        history = raw, probes[0].copy(), writes
        marks = {'0': dict(steps=[35, 35], models=['a', 'a'], optimizers=['f', 'f']),
                 '2': dict(steps=[37, 35], models=['b', 'a'], optimizers=['g', 'f'])}
        with (patch.object(audit.natural, 'STEPS', (0, 2)), patch.object(audit.teach, 'STEPS', (0, 2))):
            audit.chronology(raw, probes, writes, history, marks)
            marks['2']['steps'][0] = 36
            with self.assertRaises(AssertionError):
                audit.chronology(raw, probes, writes, history, marks)
            marks['2']['steps'][0] = 37
            probes[2][2, 0, 1] = 2
            with self.assertRaises(AssertionError):
                audit.chronology(raw, probes, writes, history, marks)

    def test_prefix_affects_preference_but_not_mixture_or_updates(self):
        flags = audit.teach.schedule()
        periods = audit.natural.periods(flags)
        raw = np.zeros((audit.END, 128, 2), np.float32)
        raw[periods['story'][0], 0, 0] = 1
        raw[periods['play'][0], 31, 0] = 2
        choices = np.zeros(audit.END, np.uint8)
        choices[-1] = 1
        tests = np.zeros((2*audit.PROBES, 128, 2), np.float32)
        tests[:, 32:, 0] = 1000
        result = audit.metrics(raw, {n: tests for n in audit.STEPS}, choices, flags, {})
        self.assertEqual(result['disagreements'], {'all': 3, 'play': 1, 'story': 1, 'return': 1})
        self.assertEqual(result['cost'], dict(targets=3145728, first=12287, second=1))
        self.assertEqual(result['online']['mix']['pair'], 0)
        self.assertEqual(result['online']['last']['second'], 1)
        self.assertEqual(result['online']['early_play']['n'], 256)
        self.assertAlmostEqual(result['probes']['256']['story']['pair'], 1/96)
        self.assertEqual(result['probes']['8192']['play']['extra'], 0.)

    def test_gates_include_both_endpoints_and_all_four_live_periods(self):
        ref = {k: dict(pair=1.) for k in ('mix', 'play', 'story', 'return')}
        full = dict(online=ref, probes={k: deepcopy(ref) for k in ('0', '8192', '12288')})
        full['probes']['0']['play']['pair'] = 1.2
        single = deepcopy(full)
        single['probes']['12288']['play']['pair'] = 1.1
        good = audit.verdict(full, full, single)
        self.assertTrue(good['passed'])
        self.assertEqual(len(good['gaps']), 8)
        boundary = deepcopy(full)
        boundary['online']['mix']['pair'] = 1.03
        self.assertTrue(audit.verdict(boundary, full, single)['tests']['full'])
        for n in (None, '8192', '12288'):
            for k in (ref if n is None else ('play', 'story')):
                trial = deepcopy(full)
                region = trial['online'] if n is None else trial['probes'][n]
                region[k]['pair'] += .031
                decision = audit.verdict(trial, full, single)
                self.assertFalse(decision['tests']['full'] or decision['passed'])
        trial = deepcopy(full)
        trial['probes']['8192']['play']['pair'] -= .031
        verdict = audit.verdict(trial, full, full)
        self.assertTrue(verdict['tests']['full'])
        self.assertFalse(verdict['tests']['retain'] or verdict['tests']['single'])

    def test_worst_order_and_smallest_passing(self):
        orders = {o: {'gates': {k: dict(passed=False, worst=.05) for k in audit.ARMS}} for o in audit.ORDERS}
        orders['SG']['gates']['Vectors'] = dict(passed=True, worst=.01)
        self.assertIsNone(audit.selection(orders)['smallest'])
        for row in orders.values():
            row['gates']['Middle'] = dict(passed=True, worst=.01)
            row['gates']['Interface'] = dict(passed=True, worst=.02)
        outcome = audit.selection(orders)
        self.assertEqual(outcome['smallest'], 'Interface')
        self.assertEqual(outcome['closest'], 'Middle')
        self.assertEqual(outcome['worst']['Vectors'], .05)


if __name__ == '__main__':
    unittest.main()
