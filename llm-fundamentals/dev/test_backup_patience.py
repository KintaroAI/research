import unittest

import numpy as np

from backup_patience import State, play, old


class Patience(unittest.TestCase):
    def setUp(self):
        self.state = State((.4, .6, 0.))
        self.raw = np.full((160, 3), 2.)
        self.raw[:8, 2] = 1.
        self.baseline = np.full(160, 2.)

    def test_does_not_vote_during_first_check(self):
        for patience in (1, 2):
            end, trace = play(self.state, 0, patience, self.raw, self.baseline, 0)
            np.testing.assert_array_equal(np.flatnonzero(trace['active']), np.arange(1, 4*patience+1))
            self.assertFalse(end.awake)
            self.assertEqual((trace['check'] | trace['active']).sum(), 5+3*patience)

    def test_one_success_resets_failures(self):
        self.raw[64:72, 2] = 1.
        state, trace = play(self.state, 0, 2, self.raw, self.baseline, 1)
        np.testing.assert_array_equal(np.flatnonzero(trace['active']), np.arange(1, 17))
        self.assertFalse(state.awake)

    def test_pending_and_unpaid(self):
        _, ref = play(self.state, 0, 2, self.raw, self.baseline, 1)
        state, a = play(self.state, 0, 2, self.raw[:40], self.baseline[:40], 1)
        self.assertEqual((state.awake, state.failures), (True, 1))
        self.raw.reshape(-1, 8, 3)[~(ref['active'] | ref['check']), :, 2] = np.nan
        _, b = play(state, 0, 2, self.raw[40:], self.baseline[40:], 1)
        for k in a:
            np.testing.assert_array_equal(np.r_[a[k], b[k]], ref[k])

    def test_one_reproduces_check(self):
        raw = np.random.default_rng(0).uniform(.1, 7., self.raw.shape)
        for phase in old.PHASES:
            _, trace = play(self.state, phase, 1, raw, self.baseline, 0)
            expected, _, votes, checks = old.play('check', phase, old.State(self.state.prob),
                                                  raw, self.baseline, 0)
            for k, v in zip(('loss','active','check'), (expected,votes,checks), strict=True):
                np.testing.assert_array_equal(trace[k], v)
