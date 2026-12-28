import unittest

import numpy as np

from earlier_checks import ARMS, PHASES, State, alarm, play


class Timing(unittest.TestCase):
    def setUp(self):
        self.start = State((.25, .75, 0.))
        self.raw = np.full((512, 3), 2.)
        self.pair = np.full(512, 2.)

    def test_exact_clock_including_partial_first_frame(self):
        for phase in PHASES:
            slots = np.arange(len(self.pair)//8) - phase//8
            expected = (slots >= 0) & (slots % 4 < 2)
            for arm in ARMS:
                _, trace = play(self.start, arm, phase, self.raw, self.pair, 0)
                np.testing.assert_array_equal(trace['paid'], expected)
                self.assertFalse(trace['moved'].any())
                np.testing.assert_array_equal(trace['vote'], expected & (arm == 'clock'))

    def test_signal_uses_only_completed_history(self):
        self.assertFalse(alarm('recent', (0.,)*15+(2.,)))
        self.assertFalse(alarm('recent', (0.,)*16+(.03,)))
        self.assertTrue(alarm('recent', (0.,)*16+(.03001,)))
        self.assertFalse(alarm('lag', (0.,)*16+(2.,)+(0.,)*15))
        self.assertTrue(alarm('lag', (0.,)*16+(2.,)+(0.,)*16))

    def test_early_check_cancels_its_own_due_slot(self):
        self.pair[160:168] = 7.
        for arm, index in [('recent', 21), ('lag', 37)]:
            _, trace = play(self.start, arm, 16, self.raw, self.pair, 0)
            np.testing.assert_array_equal(np.flatnonzero(trace['moved']), [index])
            np.testing.assert_array_equal(trace['paid'][index-1:index+3], [0, 1, 0, 1])
            self.assertEqual(trace['paid'].sum(), 32)

    def test_success_allows_next_two_paid_votes(self):
        self.raw[:8, 2] = 0.
        self.raw[8:16, 2] = 1.
        self.raw[32:40, 2] = 1.
        _, trace = play(self.start, 'fixed', 0, self.raw, self.pair, 0)
        np.testing.assert_array_equal(np.flatnonzero(trace['vote']), [1, 4, 5, 8])
        np.testing.assert_array_equal(trace['loss'][:8], self.pair[:8])
        sibling = .5 - .25*(1-2/256)**8
        self.assertAlmostEqual(trace['loss'][8], -np.log2(.25+sibling/2*(.5-.25)))

    def test_future_and_unpaid_scores_unavailable(self):
        rng = np.random.default_rng(271)
        self.raw[:] = rng.uniform(.1, 8., self.raw.shape)
        self.pair[:] = rng.uniform(.1, 8., self.pair.shape)
        for arm in ARMS:
            for phase in PHASES:
                whole, trace = play(self.start, arm, phase, self.raw, self.pair, 1)
                redacted = self.raw.copy()
                redacted[~trace['paid'].repeat(8), 2] = np.nan
                # Feed only one block at a time, with no future blocks available.
                end = self.start
                for j in range(64):
                    piece = slice(8*j, 8*j+8)
                    end, part = play(end, arm, phase, redacted[piece], self.pair[piece], 1)
                    for k, values in part.items():
                        expected = trace[k][piece] if k == 'loss' else trace[k][j:j+1]
                        np.testing.assert_array_equal(values, expected)
                self.assertEqual(whole, end)


if __name__ == '__main__':
    unittest.main()
