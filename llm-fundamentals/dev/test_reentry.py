import unittest

import numpy as np

from reader_trials import SEEDS
from reentry import decide, reentry
from research_lab.pairs import charges, mix


class TestReentry(unittest.TestCase):
    def test_one_passage(self):
        route = np.array([[1, 2, 2, 0, 2, 2, 1, 2]])
        losses = -np.log(np.tile([.8, .2], (1, 8, 1)))
        # Update by the likelihood after seeing the first joint character.
        want = [.2, .5, .68, .8, .74, (.9*.64+.1*.04)/.74, .2, .26]
        np.testing.assert_allclose(reentry(losses, route)[0], -np.log2(want))

    def test_causal(self):
        rng = np.random.default_rng(421)
        losses = rng.random((15, 36, 2))
        r = rng.integers(3, size=(15, 36))
        bits = reentry(losses, r)
        for t in range(1, 36):
            np.testing.assert_allclose(reentry(losses[:, :t], r[:, :t]), bits[:, :t])
        np.testing.assert_allclose(bits, reentry(losses[..., ::-1], np.where(r == 2, 2, 1-r)))

    def test_controls(self):
        route = np.array([[0, 0, 0], [2, 2, 1], [1, 1, 2]])
        np.testing.assert_array_equal(charges(route, 32), [35, 69, 70])
        losses = np.ones((*route.shape, 2))
        np.testing.assert_array_equal(mix(losses, route), reentry(losses, route))
        for bad in (0, 1, np.nan):
            with self.assertRaises(ValueError):
                mix(losses, route, restart=bad)

    def test_veto(self):
        def row():
            return dict(Reentry=1., Error=1.01, Second=1.03, Always=.98, saved=.35)
        groups = {s: {k: row() for k in ('First', 'Later', 'Story', 'Plain', 'Mixed')}
                  for s in (*SEEDS, 'all')}
        recovery = {'a': row(), 'b': row()}
        self.assertTrue(all(decide(groups, recovery).values()))
        recovery['a']['Second'] = 1.
        groups['2703']['Later']['Always'] = .969
        groups['2702']['Plain']['saved'] = .349
        groups['all']['First']['Error'] = 1.
        groups['all']['Mixed']['Error'] = .996
        self.assertFalse(any(decide(groups, recovery).values()))
