"""Causal assignment, exact training equivalence, mixture identities and verdicts."""
from copy import deepcopy
import unittest

import numpy as np
import torch

import slow_return as optim
from wake_parent import action, step, te, lr, fr, eb
from wake_score import mixture, gates, intervals, serving, LOG, GROUPS


class WakeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        te.configure()

    def test_total_cost_and_tie(self):
        obs = np.ones((128,2),np.float32)
        self.assertEqual(action(obs,'Skip'),0)
        obs[0,0] = 2
        self.assertIsNone(action(obs,'Skip'))
        self.assertEqual(action(obs,'Winner'),1)
        obs[-1,0] = 0
        self.assertEqual(action(obs,'Winner'),0)
        obs[-1,0] = np.nan
        with self.assertRaises(AssertionError):
            action(obs,'Winner')

    def test_winner_matches_single_and_skip_leaves_both_idle(self):
        row = torch.arange(129)%27
        nets = [te.Model(200,0,seed) for seed in (100,101)]
        with torch.no_grad():
            nets.sort(key=lambda net:float(fr.predict(net,row[None]).sum()),reverse=True)
        def pair(reverse):
            live = [deepcopy(n) for n in (nets[::-1] if reverse else nets)]
            return live, [optim.slow_optimizer(n) for n in live], [100,101]
        for reverse in (True,False):
            for arm in ('Winner','Skip'):
                actual = pair(reverse)
                reference = pair(reverse)
                raw,idx = step(actual,row,arm)
                target = 0 if reverse else (1 if arm=='Winner' else None)
                self.assertEqual(idx,target)
                if idx is not None:
                    baseline = lr.update(reference,idx,row)
                    np.testing.assert_array_equal(raw[:,idx],baseline)
                optim.compare(eb.fork.model_state(*actual),eb.fork.model_state(*reference))

    def test_equal_experts_and_best_bound(self):
        x = np.random.default_rng(437).random((12,96,1)).astype(np.float32)*5
        for n in (2,3):
            costs = np.repeat(x,n,axis=2)
            np.testing.assert_allclose(mixture(costs),x.mean(axis=1,dtype=np.float64)[:,0]/LOG)
            costs[:,:,1:] += 200
            np.testing.assert_allclose(mixture(costs),x.mean(axis=1,dtype=np.float64)[:,0]/LOG+np.log2(n)/96)

    def test_mixture_matches_sequence_mass(self):
        costs = np.random.default_rng(10).uniform(.1,3,size=(23,96,3))
        expected = -np.log2(np.prod(np.exp(-costs),axis=1).mean(axis=1))/96
        np.testing.assert_allclose(mixture(costs),expected,atol=1e-13)

    def test_idle_copy_has_no_effect(self):
        raw = np.ones((9,128),np.float32)
        live = np.arange(9)>=5
        slices = {'first':slice(5),'late':slice(5,None)}
        for arm in ('Winner','Skip','Always'):
            stats,n = serving(raw,raw,np.zeros_like(raw),live,arm,slices,True)
            early = stats['first']
            self.assertEqual(n,5)
            self.assertIsNone(early['saved'])
            self.assertAlmostEqual(early['adaptive'],1/LOG)
            self.assertEqual(early['updates_m'],5)
            self.assertEqual(stats['late']['updates_s'],4 if arm=='Winner' else 0)
            self.assertEqual(stats['late']['updates_m'],4 if arm=='Always' else 0)

    def test_prefix_and_update_are_separate(self):
        raw = np.ones((7,128),np.float32)
        saved = raw.copy()
        saved[:,:32] *= .5
        saved[:,32:] *= 2.
        stats, n = serving(raw,raw,saved,np.ones(7,bool),'Winner',{'all':slice(None)},True)
        self.assertEqual(n,0)
        self.assertEqual(stats['all']['wins'],0)
        self.assertAlmostEqual(stats['all']['guard'],2/LOG)

    def test_early_late(self):
        for offset in (276,308):
            s = intervals(offset)
            self.assertEqual(s['first'].start,offset)
            self.assertEqual(s['last'].stop,s['return'].start)
            self.assertEqual(s['last'].stop-s['last'].start,64)
            self.assertEqual(s['tail'].stop,s['back'].stop)

    def test_retention_needs_both_endpoints_and_baselines(self):
        probes = {k:dict(original=2.,adaptive=2.) for k in GROUPS}
        probes['Hio']['adaptive'] = 2.1
        mid = deepcopy(probes)
        mid['Hio']['adaptive'] = 1.9
        arm = dict(probes={'276':probes,'16660':mid,'32768':deepcopy(mid)},
                   online={k:dict(adaptive=1.9) for k in ('change','back','return')})
        arms = {name:deepcopy(arm) for name in ('Winner','Skip','Always','Store')}
        case = dict(name='Early',arms=arms,offset=276,alarm=304)
        arms['Always']['probes']['32768']['Hio']['adaptive'] = 2.1
        self.assertTrue(gates(case,'Winner')['passed'])
        self.assertFalse(gates(case,'Winner')['wake'])
        self.assertTrue(gates(case,'Winner')['useful'])
        arms['Winner']['probes']['32768']['Hio']['adaptive'] = 1.94
        self.assertFalse(gates(case,'Winner')['retain'])
        self.assertFalse(gates(case,'Winner')['passed'])

if __name__=='__main__':
    unittest.main()
