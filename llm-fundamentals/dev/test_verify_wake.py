"""Independent CPU examples for the F115 verifier. No archived reports or runs needed."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import verify_wake as v


class Forecasts(unittest.TestCase):
    def test_conditional_evidence(self):
        rng = np.random.default_rng(117)
        for count in (2, 3):
            x = rng.uniform(.01, 3., (8, 96, count))
            mass = np.ones((8, count))/count
            total = np.zeros(8)
            for target in x.transpose(1, 0, 2):
                mass *= np.exp(-target)
                p = mass.sum(1)
                total -= np.log2(p)
                mass /= p[:, None]
            np.testing.assert_allclose(v.mixture(x.sum(1)), total/96, rtol=1e-13)
            # No underflow when all whole-suffix likelihoods round to zero.
            y = np.full((2, count), 1e5)
            y[:, 1] = 1200.
            np.testing.assert_allclose(v.mixture(y), (1200.+np.log(count))/(96*v.LN2))

    def test_invitation_ties_and_suffix_independence(self):
        raw = np.ones((3, 128, 4), np.float32)
        raw[0, :, 0] = raw[1, :, 2] = 0
        raw[2, 32:, 3] = 0
        mask = np.array([[0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]], bool)
        ids, selected = v.original(raw, mask)
        np.testing.assert_array_equal(ids, [2, 0, 0])
        np.testing.assert_array_equal(selected, np.ones((3, 128)))
        mask[0, 1] = True
        with self.assertRaises(AssertionError):
            v.original(raw, mask)

    def test_guard_update_and_charges(self):
        old = np.zeros((4, 128))
        old[:, 0] = np.array([0, 3, 3, 2])*v.LN2
        moving = np.zeros_like(old)
        moving[:, 32:] = 2
        saved = moving[1:].copy()
        saved[:, 32:] = np.arange(1, 4)[:, None]
        periods = {'all': slice(None), 'inactive': slice(1)}
        mask = np.ones((4, 4), bool)
        mask[::2, :2] = False
        for arm, expected in [('Always', (4, 0)), ('Skip', (3, 0)), ('Winner', (3, 1))]:
            stats, changes, who = v.replay(arm, old, moving, saved, periods, online=True)
            np.testing.assert_array_equal(who, [0, 1, 1, 0])
            self.assertIsNone(stats['inactive']['saved'])
            g = stats['all']
            self.assertAlmostEqual(g['saved'], 2/v.LN2)
            self.assertEqual((g['available'], g['wins']), (3, 1))
            self.assertEqual((g['updates_m'], g['updates_s']), expected)
            cost = v.costs(arm, mask, 3, changes, who)
            self.assertEqual(cost, dict(original_prefixes=12, present=3, updates=sum(expected),
                                        targets=12*32+7*128+4*96,
                                        guard_targets=12*32+7*128+2*96,
                                        weights=6*4*562176, moments=8*562176*(1+expected[1])))
            frozen, writes, _ = v.replay(arm, old, moving, saved, periods, online=False)
            self.assertEqual(frozen['all']['wins'], 1)
            self.assertFalse(writes.any())

    def test_full_loss_uses_double_and_no_prefix_prior(self):
        saved = np.ones((2, 128), np.float32)
        current = saved.copy()
        current[0, 0] += np.float32(1e-6)
        current[1, 0] += 100
        saved[1, -1] += 100
        self.assertEqual(current[0].sum(), saved[0].sum())
        stats, changes, _ = v.replay('Winner', saved, current, saved,
                                     {'first': slice(1)}, online=True)
        np.testing.assert_array_equal(changes, [[0, 1], [1, 0]])
        self.assertAlmostEqual(stats['first']['adaptive'], 1/v.LN2)

    def test_phase_edges(self):
        for offset in (276, 308):
            x = np.arange(v.END)
            w = {k: x[s] for k, s in v.windows(offset).items()}
            self.assertEqual(w['all'].size, v.END)
            self.assertEqual(w['change'].size, 16384)
            self.assertEqual(w['last'][-1]+1, w['return'][0])
            np.testing.assert_array_equal(w['first'], w['change'][:64])
            np.testing.assert_array_equal(w['last'], w['change'][-64:])
            np.testing.assert_array_equal(w['return'], w['back'][:64])
            np.testing.assert_array_equal(w['tail'], w['back'][-64:])


class Protection(unittest.TestCase):
    def test_dormant_optimizer_and_clock(self):
        stamp = dict(steps=[101, 77], models=['a', 'b'], optimizers=['c', 'd'])
        later = dict(steps=[103, 77], models=['x', 'b'], optimizers=['y', 'd'])
        choices = v.updates('Skip', np.array([1, 0, 0, 1], bool))
        v.check_progress(stamp, later, choices)
        for field, value in [('steps', 78), ('models', 'z'), ('optimizers', 'z')]:
            bad = deepcopy(later)
            bad[field][1] = value
            with self.assertRaises(AssertionError):
                v.check_progress(stamp, bad, choices)
        with self.assertRaises(AssertionError):
            v.check_progress(stamp, stamp, choices)

    def test_shared_history_includes_first_distinct_update(self):
        changes = {arm: v.updates(arm, np.array([0, 0, 0, 1, 0, 0], bool)) for arm in v.TRAINED}
        raw = {a: {None: np.ones((4, 128, 2), np.float32)} for a in v.TRAINED}
        states = {a: {'fingerprints': {}} for a in v.TRAINED}
        train = {'moving': np.ones((6, 128), np.float32), 'saved_0': np.ones((6, 128), np.float32)}

        def verify():
            v.shared_history(raw, changes, states, train, {}, 2, 0)

        raw['Winner'][None][2:, :, 1] = 2  # saved has now trained once
        verify()
        raw['Winner'][None][1, 0, 1] = 2
        with self.assertRaises(AssertionError):
            verify()
        raw['Winner'][None][1, 0, 1] = 1
        raw['Skip'][None][-1, 50, 1] = 0
        with self.assertRaises(AssertionError):
            verify()

    def test_each_gate_and_recommendation_are_separate(self):
        def scores(value):
            return {k: dict(adaptive=value if k == 'Hio' else 2., original=2.) for k in v.GROUPS}
        p = {'276': scores(2.), '16660': scores(1.9), '32768': scores(1.9)}
        s = {k: dict(adaptive=2.) for k in ('change', 'return', 'back')}
        arms = {k: deepcopy(dict(online=s, probes=p)) for k in v.ARMS}
        arms['Always']['probes']['32768']['Hio']['adaptive'] = 2.
        arms['Skip']['online']['back']['adaptive'] = 2.02

        def verdict():
            return v.gates('Early', 303, arms, 'Winner')

        self.assertTrue(all(verdict().values()))
        self.assertFalse(v.gates('Early', 276, arms, 'Winner')['passed'])
        self.assertFalse(v.gates('Plain', 303, arms, 'Winner')['passed'])
        winner = arms['Winner']
        for check, d, value in (
            ('old', winner['probes']['32768']['end-G'], 2.031),
            ('keep', winner['probes']['16660']['H'], 2.031),
            ('acquire', winner['probes']['276']['Hio'], 1.91),
            ('exchange', winner['probes']['16660']['Hio'], 1.932),
            ('matched', winner['probes']['32768']['Hio'], 1.932),
            ('retain', winner['probes']['16660']['Hio'], 1.86),
            ('final', arms['Always']['probes']['32768']['H'], 1.96),
            ('live', winner['online']['change'], 2.031),
            ('first', winner['online']['return'], 2.031),
            ('back', winner['online']['back'], 2.031)):
            before, d['adaptive'] = d['adaptive'], value
            self.assertFalse(verdict()[check] or verdict()['passed'], check)
            d['adaptive'] = before
        arms['Skip']['online']['back']['adaptive'] = 2.009
        arms['Always']['probes']['32768']['Hio']['adaptive'] = 1.92
        self.assertFalse(verdict()['wake'] or verdict()['useful'])
        self.assertTrue(verdict()['passed'])

    def test_repeat_detects_state_and_forecast_corruption(self):
        a, b = Path('first'), Path('second')
        mark = dict(steps=[102, 90], models=['a', 'b'], optimizers=['c', 'd'])
        meta = dict(order='GS', case='Late', arm='Skip', alarm=333, snapshot=320,
                    source='0'*40, fingerprints={'333': mark})
        raw = {None: np.ones((4, 128, 2), np.float32)}

        def check(second, data, stamp):
            copies = [(deepcopy(meta), raw), (deepcopy(second), data)]
            with patch.object(v, 'read', return_value=meta), patch.object(
                    v, 'read_arm', side_effect=copies), patch.object(v, 'load', return_value=[]), patch.object(
                    v, 'fingerprint', side_effect=[mark, stamp]):
                v.compare_arm(a, b, 'GS', 'Late', 'Skip')

        second = dict(meta, source='1'*40)
        check(second, raw, mark)
        with self.assertRaises(AssertionError):
            check(second, raw, dict(mark, optimizers=['c', 'z']))
        with self.assertRaises(AssertionError):
            check(dict(second, snapshot=256), raw, mark)
        copied = deepcopy(raw)
        copied[None][2, 98, 1] = np.nextafter(np.float32(1.), np.float32(2.))
        with self.assertRaises(AssertionError):
            check(second, copied, mark)

    def test_silent_plain_counts_only_for_pass(self):
        case = dict(name='Early', gates={'Winner': dict(passed=True, useful=True, wake=True)})
        plain = dict(name='Plain', gates={'Winner': v.gates('Plain', None, {}, 'Winner')})
        for silent in (True, False):
            plain['gates']['Winner']['passed'] = silent
            result = v.summary_cases({'a': case, 'b': plain})
            self.assertEqual(result['passed'], silent)
            self.assertTrue(result['useful'] and result['wake'])


if __name__ == '__main__':
    unittest.main()
