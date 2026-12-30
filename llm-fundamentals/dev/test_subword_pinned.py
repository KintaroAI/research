"""F402. CPU-only path, source and decision fixtures."""
import unittest

import numpy as np

import audit402
import pinned_probe as p


class Checks(unittest.TestCase):
    def test_planted_and_decisions(self):
        p.controls()

    def test_exact_with_ties(self):
        rng = np.random.default_rng(42)
        edges = rng.integers(-1, 2, size=(80, 56), dtype='i4')
        rank = rng.permuted(np.tile(np.arange(8), (80, 1)), axis=1)
        paths, count, greedy, prior = audit402.independently(edges, rank)
        got, ties = p.select(edges, rank.argmax(1), prior)
        for k, v in got.items():
            p.eq(v, paths[k])
        p.eq(ties['optima'], count)
        p.eq(ties['greedy'], greedy)
        self.assertGreater((count > 1).sum(), 1)
        self.assertGreater((greedy > 1).sum(), 1)

    def test_no_edges(self):
        w = np.zeros((2, 56), dtype='i4')
        best, ways = audit402.optimum(w)
        p.eq(best, np.tile(np.arange(8), (2, 1)))
        p.eq(ways, [40320, 40320])
        fixed, ways = audit402.constrained(w, np.array([2, 0]))
        p.eq(fixed, [[0, 1, 3, 4, 5, 6, 7, 2], [1, 2, 3, 4, 5, 6, 7, 0]])
        p.eq(ways, [5040, 5040])

    def test_last_known(self):
        n = 8
        ids = np.arange(128*n).reshape(n, 8, 16)
        ids[:, 7] = ids[:, 3]
        prior = np.tile(np.arange(7, -1, -1), (n, 1))
        paths, _ = p.select(np.zeros((n, 56), 'i4'), np.arange(n), prior)
        text = p.read(ids, paths)
        for i in range(n):
            for k, v in paths.items():
                p.eq(text[k][i], np.concatenate([ids[i, j] for j in v[i]]))
                p.eq(text[k][i, -16:], ids[i, i])
            self.assertEqual(paths['Pair'][i, 0], int(i == 0))
            self.assertEqual(paths['RandomPair'][i, 0], 7-int(i == 7))

    def test_compare(self):
        n = 24
        ranks = np.tile(np.arange(8), (n, 1))
        paths, ties = p.select(np.zeros((n, 56), 'i4'), ranks.argmax(1), ranks)
        paths['True'] = ranks
        paths['TruePair'] = ranks[:, -2:]
        costs = {k: np.full((n, 32), 2.) for k in paths}
        costs['True'] -= .10
        costs['Search'] -= .04
        costs['Walk'] -= .035
        costs['Walk'][0] += .002
        report = p.compare(costs, paths, ties, ranks)
        audit402.recount(report, costs, paths, ranks)
        self.assertEqual(report['decision'], 'success')
        self.assertAlmostEqual(report['primary']['retention'], .4)
        self.assertEqual(report['secondary']['decision'], 'success')
        costs['Walk'] += .019
        failed = p.compare(costs, paths, ties, ranks)
        self.assertEqual(failed['secondary']['decision'], 'negative')
        costs['Search'] += .05
        negative = p.compare(costs, paths, ties, ranks)
        self.assertEqual(negative['decision'], 'negative')
        self.assertEqual(negative['secondary']['decision'], 'inconclusive')
        audit402.recount(negative, costs, paths, ranks)
        costs['Latest'][0, 0] = np.inf
        with self.assertRaises(AssertionError):
            p.compare(costs, paths, ties, ranks)

    def test_bad_slots_or_edges(self):
        bad = np.zeros((1, 56), dtype='i4')
        with self.assertRaises(AssertionError):
            p.select(bad, np.array([1]), np.zeros((1, 8)))
        with self.assertRaises(AssertionError):
            p.select(bad, np.array([8]), np.arange(8)[None])
        with self.assertRaises(AssertionError):
            p.select(bad.astype(float), np.array([1]), np.arange(8)[None])


if __name__ == '__main__':
    unittest.main()
