import unittest

import numpy as np

import access_backup as f100
import earlier_checks as f106
import every_vote as f108
import vote_hindsight as future


class EveryVote(unittest.TestCase):
    def test_first_called_block_can_vote(self):
        prob = (.4, .6, 0.)
        raw = np.full((64, 3), 2.)
        raw[:8, 2] = 0.
        _, old = f106.play(f106.State(prob), 'fixed', 0, raw, np.full(64, 2.), 0)
        actual, _ = f108.route(prob, raw, old['paid'], 0)
        self.assertEqual(old['loss'][0], 2.)
        self.assertAlmostEqual(actual[0], -np.log2(.2 + .8*.25))
        self.assertTrue(old['paid'][0])
        self.assertFalse(old['vote'][0])

    def test_replay_one_block_at_a_time(self):
        raw = np.random.default_rng(106).uniform(.1, 7., (512, 3))
        prob = (.3, .7, 0.)
        pair = f100.route(prob, raw, np.zeros(64, bool), 1)[0]
        for mode in f108.PAIRS:
            for phase in f106.PHASES:
                state = f106.State(prob)
                _, original = f106.play(state, mode, phase, raw, pair, 1)
                paid = original['paid']
                expected, end = f108.route(prob, raw, paid, 1)
                prior = prob
                for j in range(64):
                    sl = slice(j*8, j*8+8)
                    # Derive the schedule without any real backup outcomes,
                    # then reveal the actual backup only if paid.
                    mock = raw[sl].copy()
                    mock[:, 2] = 100.
                    state, step = f106.play(state, mode, phase, mock, pair[sl], 1)
                    self.assertEqual(step['paid'][0], paid[j])
                    mock[:, 2] = raw[sl, 2] if paid[j] else np.nan
                    part, prior = f108.route(prior, mock, step['paid'], 1)
                    np.testing.assert_array_equal(part, expected[sl])
                self.assertEqual(prior, end)


class Hindsight(unittest.TestCase):
    def test_mask_counts(self):
        self.assertEqual([len(x) for x in (future.FRAMED, future.FLEXIBLE, future.RELAXED)],
                         [1296, 12870, 39203])
        self.assertTrue(np.isin(future.FRAMED, future.FLEXIBLE).all())
        self.assertTrue(np.isin(future.FLEXIBLE, future.RELAXED).all())

    def test_all_short_masks_against_forward_scores(self):
        priors = np.array([[.35, .65, 0.], [.1, .5, .4]])
        raw = np.random.default_rng(108).uniform(.1, 8., (48, 3))
        probs = future.likelihoods(raw)
        costs = -np.log2(probs @ future.starting_weights(priors).T)
        for code, row in enumerate(costs):
            mask = np.array(list(format(code, '06b'))) == '1'
            for i, prior in enumerate(priors):
                direct = f100.route(prior, raw, mask, 0)[0].sum()
                self.assertAlmostEqual(direct, row[i], places=10)
                self.assertLessEqual(-np.log2(probs[code].max()), direct+1e-11)

    def test_two_of_four_has_a_cost_when_help_is_concentrated(self):
        raw = np.full((128, 3), 2.)
        raw[:64, 2] = 0.
        raw[64:, 2] = 10.
        prior = np.tile([.8, .2, 0.], (4, 1))
        paid = np.tile([True, True, False, False], (4, 4))
        observed = np.array([f108.route(p, raw, m, 0)[0] for p, m in zip(prior, paid)])
        result = future.visit(raw, prior, observed, paid)
        self.assertTrue((result['flexible_loss'] < result['framed_loss']).all())
        self.assertTrue((result['flexible_mask'] == 0xff00).all())


if __name__ == '__main__':
    unittest.main()
