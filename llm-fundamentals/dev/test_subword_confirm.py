"""F386. Synthetic controls for fresh paired addresses and matched literal-budget calibration."""
import unittest

import numpy as np

import audit386
import confirm_panel as panel
import confirm_probe as probe
from test_subword_finalists import Finalists,Acceptance,Width,Long,StoryBank,Prekeys


eq = np.testing.assert_array_equal


class Confirm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3868)

    def test_addresses(self):
        current = panel.plan(False)
        expected = audit386.assignment(current)
        for a,b in zip(expected,probe.old.visibility(current),strict=True):
            eq(a,b)
        current['query'][1,:2] = current['query'][1,1::-1]
        with self.assertRaises(AssertionError):
            audit386.assignment(current)
        pilot = panel.plan(True)
        self.assertEqual(pilot['bank'].shape,(2,384))
        self.assertEqual(len(probe.old.visibility(pilot)[1]),256)

    def test_ties_and_margins(self):
        x = np.ones((3,4,96))
        ref = np.full((3,64),1.5)
        x[0,0] *= 1.5
        x[1,1] *= .5
        x[2,2] *= .25
        for n in (2,4):
            rank,z = probe.prior.signals(x[:,:n],ref)
            check,fields = audit386.price_inputs(x[:,:n],ref)
            eq(rank,check)
            eq(z,fields)
            eq(rank,[1,1,2 if n==4 else 0])
            eq(z[:,1],[0 if n==4 else 48,48,72 if n==4 else 0])

    def test_damage_beyond_two(self):
        plan = dict(bank=np.arange(1536).reshape(2,768),query=np.tile(np.arange(1536),(2,1)))
        ref = self.rng.random((3072,64))
        cost = self.rng.random((3072,4,96))
        candidates = (np.arange(1536)[:,None]+np.arange(4)[None,:])%768
        choices = dict(observed=cost,final=np.stack([candidates,candidates]))
        rule,fit = probe.fit_rare(plan,choices,ref)
        self.assertGreater(min(fit.values()),100)
        choices['observed'][:,2:] += .25
        altered,counts = probe.fit_rare(plan,choices,ref)
        self.assertEqual(rule['Rare2'],altered['Rare2'])
        self.assertEqual(fit['Rare2'],counts['Rare2'])
        self.assertNotEqual(rule['Rare4'],altered['Rare4'])

    def test_strict(self):
        self.assertEqual(probe.checks(),16)
        rule = dict(mean=[1.,0.],sd=[1.,1.],beta=[0.,1.,0.],threshold=0.)
        decision = probe.select('Rare2',np.array([[1.,5.],[1.2,0.],[.9,1.]]),dict(Rare2=rule))
        eq(decision['accepted'],[False,True,False])

    def test_cost_checks(self):
        pilot = panel.plan(True)
        size = pilot['query'].shape
        def repeat(k):
            return np.broadcast_to(np.arange(k),(*size,k)).copy()
        trace = {'W64-path':repeat(254),'W64-leaf':repeat(192),'rare':repeat(4),
                 'tree':repeat(4),'used':repeat(5),'info':repeat(3)}
        check = probe.paths(pilot,trace)
        self.assertEqual(check['leaves'],192)
        trace['used'][1,100,2] = 145
        with self.assertRaises(AssertionError):
            probe.paths(pilot,trace)
        trace['used'][1,100,2] = 144
        trace['tree'][0,14,1] = 0
        with self.assertRaises(AssertionError):
            probe.paths(pilot,trace)


if __name__=='__main__':
    unittest.main()
