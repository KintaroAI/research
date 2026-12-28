"""C94 tests using synthetic signals and disjoint labels."""
import unittest

import numpy as np

import asking_once as runner
import check_asking_once as audit
from test_crossed_pairs import signals


class Asking(unittest.TestCase):
    def test_equal_weight_over_orders(self):
        np.testing.assert_array_equal(runner.WEIGHTS, audit.WEIGHT)
        np.testing.assert_array_equal(runner.WEIGHTS[1:].sum(axis=1), np.full(15, 12))
        for mask in range(1, 16):
            rows = [i for i in range(4) if mask & (1 << i)]
            self.assertEqual(runner.EARLY[mask].argmax(), rows[0])
            self.assertEqual(runner.LATE[mask].argmax(), rows[-1])

    def test_all_table_completions_and_no_consistent_route(self):
        agent = runner.Learner(1, 3)
        a = np.array([[0, 1, 2]])
        b = np.array([[3, 2, 1]])
        self.assertEqual(int(agent.panel().count[0]), 48)
        agent.update(a, np.array([True]))
        p = agent.panel()
        self.assertEqual(int(p.count[0]), 24)
        forecast, ones, leaders = p.predict(b)
        self.assertTrue(forecast.all())
        self.assertEqual((int(ones[0]), int(leaders[0])), (12, 0))
        agent.update(a, np.array([False]))
        self.assertTrue((agent.conflict == 1).all())
        self.assertEqual(int(agent.panel().count[0]), 48)
        self.assertFalse(agent.panel().predict(a)[0].any())

    def test_priority_reverse_and_tied_votes(self):
        agent = runner.Learner(1, 2)
        agent.update(np.array([[0, 0]]), np.array([True]))
        agent.update(np.array([[1, 1]]), np.array([False]))
        pred, ones, dissent = agent.panel().predict(np.array([[0, 1]]))
        self.assertEqual(pred.tolist(), [[True, False, False]])
        self.assertEqual((int(ones[0]), int(dissent[0])), (4, 1))

    def test_unrequested_labels_cannot_change_choice_or_update(self):
        codes = signals()[:3]
        y = runner.old.goal(2, '0001')
        rows, rest = np.arange(8)[None, :], np.arange(8, 16)[None, :]
        base = runner.episodes(rows, rest, codes, y)
        for chosen in range(8):
            changed = y.copy()
            changed[8:] ^= 1
            changed[8+chosen] ^= 1
            variant = runner.episodes(rows, rest, codes, changed)
            for key in base:
                if key != 'after':
                    np.testing.assert_array_equal(base[key], variant[key])
            np.testing.assert_array_equal(base['after'][:, chosen], variant['after'][:, chosen])
        # Only the first four are offered in the first pool. Change the other messages.
        altered = codes.copy()
        altered[:, 12:] = 0
        result = runner.episodes(rows, rest, altered, y)
        for k in ('split', 'simple'):
            self.assertEqual(result[k][0, 0], base[k][0, 0])

    def test_duplicate_route_does_not_change_posterior(self):
        a, b = runner.Learner(1, 1), runner.Learner(1, 2)
        for i in (1, 2, 1, 3):
            for model, width in [(a, 1), (b, 2)]:
                model.update(np.full((1, width), i), np.array([bool(i % 2)]))
        test = np.array([[0, 1, 2, 3]*4])
        np.testing.assert_array_equal(a.panel().frozen(test), b.panel().frozen(test.repeat(2, axis=0)))

    def test_exhaustive_synthetic_results_and_evidence(self):
        for parts, split, rule, group in [((0, 1), 2, '0001', 'NeitherDifferent'),
                                           ((2, 2), 0, '1110', 'NeitherSame')]:
            codes = signals(parts)[:3]
            y = runner.old.goal(split, rule)
            buckets = tuple(tuple(sorted(audit.c91.fixed_keys(p))) for p in codes)
            expected = audit.reconstruct((buckets, audit.mask(y), group == 'NeitherDifferent'))
            result, _ = runner.evaluate_task(codes, y, group)
            self.assertEqual(result, expected)
            counts = result['counts']
            self.assertEqual(counts['pools'], 900900)
            self.assertEqual(counts['held'], 4*900900)
            rows, seen = runner.old.subsets(8)
            trace = runner.c91.train(len(rows), runner.c91.stream(rows, signals(parts), y), signals(parts))
            prior = runner.c91.measure(y, seen, 8, trace, len(codes) == 3)
            self.assertEqual(counts['Priority_live'], prior['counts']['Cross_live'])
            self.assertEqual(counts['Priority_None_held'], prior['counts']['Cross_held']*420)
            if len(codes) == 2:
                self.assertEqual(counts['Priority_Leaders_held'], counts['Priority_Uniform_held'])
                self.assertEqual(counts['leader_tied'], 900900)
                self.assertGreater(counts['no_fit'], 0)
            else:
                self.assertEqual(counts['no_fit'], 0)
                self.assertEqual(result['blocked']['patterns'], prior['counts']['old_clean'])

    def test_all_question_pools_are_disjoint(self):
        for offered, held in zip(runner.POOLS, runner.POOLS[::-1], strict=True):
            self.assertEqual(len(set(offered) | set(held)), 8)
        self.assertEqual(np.bincount(runner.POOLS.ravel()).tolist(), [35]*8)


if __name__ == '__main__':
    unittest.main()
