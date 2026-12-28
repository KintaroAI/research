"""Synthetic examples for the independent F117 audit."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import verify_spelling as v


def coefficients(perm):
    result = {str(n): np.eye(27, dtype=np.float32)[perm] for n in v.READINGS}
    result['continuous'] = np.ones(160*128)
    return result


class Discovery(unittest.TestCase):
    def test_identity_last_64_passages_and_gain_units(self):
        raw = np.full((160, 128), 1.029*v.LN2)
        raw[:96] = 10
        archive = coefficients(v.IDENTITY)
        result = v.discovery(archive, raw)
        self.assertTrue(result['accepted'])
        self.assertAlmostEqual(result['gain'], .029)
        raw[96] += .1*v.LN2
        self.assertFalse(v.discovery(archive, raw)['accepted'])
        self.assertTrue(v.discovery(coefficients(v.SWAP), raw)['accepted'])

    def test_disagreement_or_nonpermutation_uses_identity(self):
        raw = np.ones((160, 128))
        archive = coefficients(v.SWAP)
        archive['144'] = np.eye(27)
        for a in (archive, coefficients([1]*27)):
            lock = v.discovery(a, raw)
            self.assertFalse(lock['accepted'])
            np.testing.assert_array_equal(v.alphabet(lock), np.arange(256))
        table = v.alphabet(v.discovery(coefficients(v.SWAP), raw))
        self.assertEqual(bytes(table[list(b'i wi o\xff')]), b'o wo i\xff')

    @torch.no_grad()
    def test_tied_embedding_sample_matches_relabeling_all_tokens(self):
        net = v.f113.Model(200, 0, 713).eval().double()
        original = net.embed.weight.detach().clone()
        maps = coefficients(v.SWAP)
        rows = np.random.default_rng(614).choice([105, 111, 32], (160, 129)).astype(np.uint8)
        for n in (0, 128, 144):
            text = rows[n].tobytes()
            if n:
                text = text.translate(bytes.maketrans(b'io', b'oi'))
            ids = torch.tensor([list(text)])
            logits = net(ids[:, :-1])[0]
            loss = torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction='none')
            maps['continuous'][128*n:128*(n+1)] = loss.numpy()/v.LN2
        v.check_map(net, maps, rows, 'tied')
        self.assertTrue(torch.equal(net.embed.weight, original))
        maps['continuous'][128*144] += 1
        with self.assertRaises(AssertionError):
            v.check_map(net, maps, rows, 'wrong trace')

    def test_both_directions_on_all_three_pairs(self):
        text = np.full((3584, 129), 105, np.uint8)
        base = np.arange(3584)
        transformed = base.copy()
        for key in ('S', 'G', 'H'):
            a, b = v.GROUPS[key], v.GROUPS[key+'io']
            text[b] = 111
            transformed[b], transformed[a] = base[a], base[b]
        v.paired(transformed, base, v.SWAP, text, 'correct')
        text[v.GROUPS['Gio'], 0] = 105
        with self.assertRaises(AssertionError):
            v.paired(transformed, base, v.SWAP, text, 'wrong context')
        text[v.GROUPS['Gio'], 0] = 111
        transformed[v.GROUPS['Sio']] += 1
        with self.assertRaises(AssertionError):
            v.paired(transformed, base, v.SWAP, text, 'wrong prediction')


class Access(unittest.TestCase):
    def test_wait_for_both_rivals_and_charge_crossing(self):
        # An initial prefix tie belongs to original. First only one rival
        # trails by eight bits. On target two they both trail by exactly eight.
        raw = np.zeros((1, 128, 3))
        raw[0, 32, 1:] = np.array([8, 7])*v.LN2
        raw[0, 33, 2] = v.LN2
        raw[0, 34:, 0] = 3*v.LN2
        cost, full, fast = v.agreement(raw, np.ones((1, 4), bool))
        expected = -np.log2((1+2/256)/3)+94*3
        self.assertAlmostEqual(cost[0]*96, expected)
        self.assertEqual(full[0], 32*6+3*96)
        self.assertEqual(fast[0], 32*6+96+2*2)

    def test_contradiction_and_no_prior_from_prefix(self):
        raw = np.zeros((2, 128, 2))
        raw[:, 0, 0] = 100
        raw[0, 32, 1] = 9*v.LN2
        raw[0, 33, 0] = 18*v.LN2
        mask = np.array([[True, True, False, False]]*2)
        cost, full, fast = v.agreement(raw, mask)
        self.assertAlmostEqual(cost[0]*96, -np.log2((2**-18+2**-9)/2))
        self.assertEqual(fast[0], 32*3+96+2)
        self.assertEqual(cost[1], 0)
        self.assertEqual(fast[1], full[1])

    def test_partial_participation_and_stable_evidence(self):
        x = np.full((4, 128), 200.)
        y = np.full((2, 128), 201.)
        stats = v.report(x, x, y, {'before': slice(2), 'all': slice(None)})
        self.assertIsNone(stats['before']['pair'])
        self.assertIsNone(stats['before']['second'])
        self.assertAlmostEqual(stats['before']['adaptive'], 200/v.LN2)
        self.assertAlmostEqual(stats['all']['pair'], 200/v.LN2+1/96)
        self.assertAlmostEqual(stats['all']['second'], 201/v.LN2)
        self.assertAlmostEqual(stats['all']['adaptive'], 200/v.LN2+np.log2(1.5)/192)

    def test_peak_discovery_separate_from_persistent_payloads(self):
        mask = np.ones((v.END, 4), bool)
        costs = {k: v.cost(k, 303, mask) for k in (*v.METHODS, 'Winner', 'Always')}
        self.assertEqual({x['targets'] for x in costs.values()}, {v.END*352+128*(v.END-303)})
        self.assertEqual(costs['Shared']['map_targets'], 20480)
        self.assertEqual(costs['Shared']['map_bytes'], 27)
        self.assertEqual(costs['Duplicate']['map_updates'], 0)
        self.assertEqual(costs['Winner']['moments'], costs['Shared']['moments']*2)
        self.assertEqual(costs['Always']['weights']-costs['Shared']['weights'], 2248704)
        self.assertEqual(costs['Frozen']['updates'], 463)
        self.assertEqual(costs['Frozen']['moments'], 0)
        self.assertEqual(v.cost('Frozen', None, mask), v.cost('Winner', None, mask))


class Decisions(unittest.TestCase):
    def test_interface_learning_and_early_release_are_distinct(self):
        p = {k: dict(original=2., adaptive=2., agree=2.01, targets=100, fast=90) for k in v.GROUPS}
        live = {k: dict(adaptive=2.) for k in ('change', 'return', 'back')}
        arms = {k: dict(online=deepcopy(live), probes={n: deepcopy(p) for n in ('276', '16660', '32768')})
                for k in ('Winner', *v.METHODS)}
        op, mid, end = arms['Shared']['probes'].values()
        op['Hio']['adaptive'] = 2.1
        for k in ('Frozen', 'Duplicate'):
            for n in ('16660', '32768'):
                for name in ('H', 'Hio'):
                    arms[k]['probes'][n][name]['adaptive'] = 2.04
        case = dict(arms=arms, name='Early', lock=dict(accepted=True, permutation=v.SWAP))
        self.assertTrue(all(v.gates(case).values()))
        end['Gio']['fast'] += 1
        self.assertFalse(v.gates(case)['cheap'])
        self.assertTrue(v.gates(case)['passed'])
        arms['Frozen']['probes']['32768']['H']['adaptive'] = 2.
        self.assertFalse(v.gates(case)['practice'])
        self.assertTrue(v.gates(case)['benefit'])
        case['lock']['permutation'] = v.IDENTITY
        self.assertFalse(v.gates(case)['passed'])
        mid['end-S']['adaptive'] = 2.031
        self.assertFalse(v.gates(case)['older'])
        arms['Winner']['online']['return']['adaptive'] = 1.969
        self.assertFalse(v.gates(case)['live'])

    def test_repeat_rejects_changed_map_or_forecast(self):
        state = dict(order='SG', case='Early', source='1'*40)
        fake = (state, coefficients(v.SWAP), np.zeros(12), {None: np.zeros(6)})
        for change in (1, 2, 3):
            second = deepcopy(fake)
            if change == 1:
                second[1]['128'][2, 0] += .001
            elif change == 2:
                second[2][0] = 1
            else:
                second[3][None][4] = 1
            with patch.object(v, 'archive', side_effect=[deepcopy(fake), second]):
                with self.assertRaises(AssertionError):
                    v.compare(Path('first'), Path('repeat'))


if __name__ == '__main__':
    unittest.main()
