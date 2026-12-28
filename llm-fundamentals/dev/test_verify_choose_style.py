"""F126 auditing tests built from synthetic predictions and tensors, without training."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import verify_choose_style as audit


def starter():
    model, state = {}, {}
    for i, (key, shape) in enumerate(audit.prior.shapes().items()):
        p = model[key] = torch.full(shape, float(i+1))
        state[i] = dict(exp_avg=-p, exp_avg_sq=p.square(), step=torch.tensor(7.))
    group = dict(audit.prior.ADAM, params=list(state))
    return dict(model=model, opt=dict(state=state, param_groups=[group]), step=7)


def children(base, arm):
    active, pair = audit.names(arm), []
    for _ in range(2):
        model = {k: p.clone() if k in active else p.detach() for k, p in base['model'].items()}
        state = {i: deepcopy(base['opt']['state'][list(model).index(k)]) for i, k in enumerate(active)}
        group = dict(audit.prior.ADAM, params=list(state))
        pair.append(dict(model=model, opt=dict(state=state, param_groups=[group]), step=base['step']))
    return pair


class Inventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.base = starter()

    def test_membership_depth_and_physical_costs(self):
        sets = {}
        sizes = (314624, 316416, 364032, 380160, 380160, 315008)
        for arm, size in zip(audit.ARMS, sizes, strict=True):
            sets[arm] = set(audit.names(arm))
            stamp, cost = audit.snapshot(children(self.base, arm), arm, self.base)
            self.assertEqual(stamp['steps'], [7, 7])
            self.assertEqual(stamp['models'][0], stamp['models'][1])
            self.assertEqual(stamp['optimizers'][0], stamp['optimizers'][1])
            self.assertEqual(cost, dict(private=size, weights=562176+size, moments=4*size, bytes=4*(562176+5*size)))
        first = children(self.base, 'Feedforward')
        self.assertEqual(audit.snapshot(first, 'Feedforward', self.base),
                         audit.prior.snapshot(first, 'Feedforward', self.base))
        ff = {k for k in self.base['model'] if '.ff.' in k}
        self.assertEqual(sets['Feedforward'], ff)
        self.assertEqual(sets['Norms'], ff | {k for k, p in self.base['model'].items() if p.ndim == 1})
        self.assertEqual(sets['Interface']-ff, {'embed.weight', 'pos', 'norm.weight', 'norm.bias'})
        self.assertEqual(sets['Early']-ff, {'first.out.weight', 'first.qkv.weight'})
        self.assertEqual(sets['Late']-ff, {'last.out.weight', 'last.qkv.weight'})
        self.assertEqual(sets['Two'], {k for k in self.base['model'] if k.startswith(('first.', 'mid.'))})

    def test_illegal_aliases_duplicate_and_drift(self):
        for bad in ('shared', 'private', 'clock', 'moments', 'drift', 'hyperparameter', 'negative', 'slot'):
            pair = children(self.base, 'Late')
            model = pair[1]['model']
            opt = pair[1]['opt']
            state = opt['state'][0]
            if bad == 'shared':
                model['first.out.weight'] = model['first.out.weight'].clone()
            elif bad == 'private':
                model['last.qkv.weight'] = pair[0]['model']['last.qkv.weight']
            elif bad == 'clock':
                state['step'].add_(1)
            elif bad == 'moments':
                state['exp_avg'] = pair[0]['opt']['state'][0]['exp_avg']
            elif bad == 'drift':
                state['exp_avg'].add_(1)
            elif bad == 'hyperparameter':
                opt['param_groups'][0]['lr'] = .001
            elif bad == 'negative':
                state['exp_avg_sq'].fill_(-1)
            else:
                del opt['state'][0]
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                audit.snapshot(pair, 'Late', self.base)

    def test_compare_rehashes_and_frozen_group_cannot_move(self):
        arm = 'Two'
        pair = children(starter(), arm)
        stamp, counts = audit.snapshot(pair, arm)
        state = dict(order='GS', arm=arm, torch='test', keys=audit.names(arm), counts=counts,
                     fingerprints={'0': stamp, '2': stamp})
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/'a', Path(tmp)/'b'
            for folder in (a, b):
                folder.mkdir()
                state['source'] = folder.name*40
                (folder/'state.json').write_text(json.dumps(state))
                for n in (0, 2):
                    torch.save(pair, folder/f'{n:05}.pt')
                    np.save(folder/f'test_{n:05}.npy', np.zeros(2))
                for name in ('online', 'choices'):
                    np.save(folder/(name+'.npy'), np.zeros(2))

            def compare():
                return audit.same_run(a, b, 'GS', arm, steps=(0, 2))

            self.assertEqual(compare(), ('a'*40, 'b'*40))
            np.save(b/'choices.npy', np.ones(2))
            with self.assertRaises(AssertionError):
                compare()
            np.save(b/'choices.npy', np.zeros(2))
            weight = pair[1]['opt']['state'][0]['exp_avg']
            weight.add_(1)
            torch.save(pair, b/'00002.pt')
            with self.assertRaises(AssertionError):
                compare()
            weight.sub_(1)
            pair[0]['model']['last.out.weight'].add_(1)
            state['fingerprints']['2'] = audit.snapshot(pair, arm)[0]
            torch.save(pair, b/'00002.pt')
            (b/'state.json').write_text(json.dumps(state))
            with self.assertRaises(AssertionError):
                audit.checkpoints(b, 'GS', arm, steps=(0, 2))


class Routing(unittest.TestCase):
    def setUp(self):
        self.raw = np.ones((6, 128, 2), np.float32)
        self.probe = np.ones((4, 128, 2), np.float32)
        full = self.raw.copy()
        full[1, 0, 0] += 1
        self.full = np.array([0, 1, 0, 0, 0, 0], np.uint8)
        self.opening = audit.Openings((full, self.probe.copy(), self.full))

    def test_update_over_all_targets_tie_and_reference_override(self):
        self.raw[1, -1, 0] -= .5
        self.raw[3, 0, 0] += 2
        self.raw[3, -1, 0] -= .5
        self.raw[5, -1, 0] += 1
        expected = np.array([0, 0, 0, 1, 0, 1], np.uint8)
        self.opening.check(self.raw, self.probe, expected)
        for i in (0, 3, 4, 5):
            wrong = expected.copy()
            wrong[i] ^= 1
            with self.assertRaises(AssertionError):
                self.opening.check(self.raw, self.probe, wrong)
        with self.assertRaises(AssertionError):
            self.opening.check(self.raw, self.probe, self.full)

    def test_common_forecasts_cover_both_first_writes(self):
        # Full writes to copy one at row 1. The two candidates wait until 4 and 3.
        self.raw[4, 0, 0] = 2
        choices = np.array([0, 0, 0, 0, 1, 0], np.uint8)
        self.opening.check(self.raw, self.probe, choices)
        self.raw[3, 0, 0] = 5
        self.raw[4, 0, 1] = 1.5
        choices[3] = 1
        self.opening.check(self.raw, self.probe, choices)
        self.raw[3, 0, 1] = 1.5
        with self.assertRaises(AssertionError):
            self.opening.check(self.raw, self.probe, choices)
        self.raw[3, 0, 1] = 1
        self.probe[2, 99, 0] = 3
        with self.assertRaises(AssertionError):
            self.opening.check(self.raw, self.probe, choices)

    def test_no_second_write_extends_the_comparison_to_the_end(self):
        updates = np.zeros(6, np.uint8)
        self.opening.check(self.raw, self.probe, updates)
        self.raw[-1, -1, 1] = 2
        with self.assertRaises(AssertionError):
            self.opening.check(self.raw, self.probe, updates)

    def test_source_partition_counts_raw_role_swaps(self):
        flags = audit.teach.schedule()
        full = flags.astype(np.uint8)
        swapped = 1-full
        self.assertEqual(audit.differences(swapped, full, flags),
                         {'all': 12288, 'story': 6144, 'play': 2048, 'return': 4096})
        swapped[:] = full
        swapped[[np.flatnonzero(flags)[0], 8192, 12287]] ^= 1
        self.assertEqual(audit.differences(swapped, full, flags),
                         {'all': 3, 'story': 0, 'play': 1, 'return': 2})

    def test_update_clocks_and_inactive_state(self):
        probes = {n: self.probe.copy() for n in audit.STEPS}
        marks = {str(n): dict(steps=[7+n, 7], models=[str(n), '0'], optimizers=[str(n), '0'])
                 for n in audit.STEPS}
        initial = dict(steps=[7], models=['0'], optimizers=['0'])
        decisions = np.zeros(12288, np.uint8)
        audit.natural.stamps(initial, decisions, marks, probes)
        decisions[8191] = 1
        with self.assertRaises(AssertionError):
            audit.natural.stamps(initial, decisions, marks, probes)
        decisions[8191] = 0
        marks['2048']['optimizers'][1] = 'different'
        with self.assertRaises(AssertionError):
            audit.natural.stamps(initial, decisions, marks, probes)

    def test_inclusive_gates_and_early_speed_is_diagnostic(self):
        values = {k: dict(pair=1.) for k in ('mix', 'story', 'play', 'return', 'early_play')}
        full = dict(probes={str(i): deepcopy(values) for i in audit.STEPS}, online=values)
        full['probes']['0']['play']['pair'] = 1.03
        single = deepcopy(full)
        single['probes']['12288']['play']['pair'] = 1.03
        candidate = deepcopy(full)
        candidate['online']['early_play']['pair'] = 9.
        candidate['online']['return']['pair'] = 1.03
        candidate['probes']['8192']['story']['pair'] = 1.03
        gate = audit.prior.verdict(candidate, full, single)
        self.assertTrue(gate['passed'])
        self.assertEqual(len(gate['gaps']), 8)
        candidate['online']['return']['pair'] += 1e-5
        self.assertFalse(audit.prior.verdict(candidate, full, single)['tests']['full'])
        candidate['probes']['8192']['play']['pair'] -= .04
        self.assertFalse(audit.prior.verdict(candidate, full, single)['tests']['retain'])

    def test_size_and_worst_ties_follow_table_order(self):
        groups = {o: dict(gates={k: dict(passed=False, worst=.04) for k in audit.ARMS}) for o in audit.ORDERS}
        self.assertIsNone(audit.selection(groups)['smallest'])
        for group in groups.values():
            for k in ('Early', 'Late'):
                group['gates'][k] = dict(passed=True, worst=.01)
        self.assertEqual(audit.selection(groups)['smallest'], 'Early')
        self.assertEqual(audit.selection(groups)['closest'], 'Early')
        for order in audit.ORDERS:
            groups[order]['gates']['Norms'] = dict(passed=True, worst=.02)
            groups[order]['gates']['Two'] = dict(passed=True, worst=.029)
        self.assertEqual(audit.selection(groups)['smallest'], 'Two')
        groups['SG']['gates']['Two'] = dict(passed=False, worst=.031)
        self.assertEqual(audit.selection(groups)['smallest'], 'Norms')


if __name__ == '__main__':
    unittest.main()
