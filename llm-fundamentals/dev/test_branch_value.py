"""Synthetic checks for F00057. No probe loading."""
import unittest
import numpy as np

import branch_value as b
from test_prune_counts import fixture


class TestBranchValue(unittest.TestCase):
    def test_root_and_charges(self):
        tree, _ = fixture()
        self.assertEqual(int(b.charges(tree.levels[0])[0]), 337)
        self.assertEqual(sum(int(b.charges(x).sum()) for x in tree.levels.values()),
                         sum(x.nbytes for x in tree.records().values()))

    def test_many_successors_and_suffix_parent(self):
        full, _ = fixture()
        scores = b.score_training(full, chunk=7)
        other = b.score_training(full)
        for d in range(1, 9):
            np.testing.assert_array_equal(scores[d], other[d])
        # Expand every possible next answer after the same observed prefix.
        row = np.zeros((27, 9), np.int64)
        row[:, -1] = np.arange(27)
        code = int(full.levels[8]['contexts'][-1])
        for i in range(7, -1, -1):
            code, digit = divmod(code, 27)
            row[:, i] = digit
        p = np.full(27, 1/27)
        for d in range(9):
            table = full.levels[d]
            contexts = b.st.code(row, d)
            n, kinds, count = b.st.read(table, contexts, row[:, 8])
            q = p
            p = (count + 8*kinds*q) / (n + 8*kinds)
            if d:
                j = np.searchsorted(table['contexts'], contexts[0])
                expected = n[0]*sum(p*np.log2(p/q))/(13+12*kinds[0])
                self.assertAlmostEqual(scores[d][j], expected, places=12)

    def test_rank_order_and_budget_hole(self):
        scores = np.array([1., 0., 2., 1., 1.])
        costs = np.array([25, 25, 25, 49, 25])
        mask, order, n = b.prefix(scores, costs, 98)
        np.testing.assert_array_equal(order, [2, 0, 3, 4, 1])
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(mask, [True, False, True, False, False])
        self.assertEqual(b.prefix(scores, costs, 99)[2], 3)
        with self.assertRaises(ValueError):
            b.prefix(scores, costs, -1)

    def test_skip_parent(self):
        tree, rows = fixture()
        mask = {d: np.full(len(t['contexts']), d in (0, 8), bool) for d, t in tree.levels.items()}
        result = b.pack(tree, mask)
        self.assertEqual(set(result.levels), {0, 8})
        p = np.full(len(rows), 1/27)
        for d in (0, 8):
            t, v, x = b.st.read(tree.levels[d], b.st.code(rows, d), rows[:, 8])
            p = (x + p*(8*v)) / (t + 8*v)
        loss, depth, count = b.f56.predict(result, rows)
        np.testing.assert_allclose(loss, -np.log2(p), atol=1e-12)
        self.assertTrue((depth == 8).all() and (count > 0).all())
        self.assertFalse(np.allclose(loss, b.f56.predict(tree, rows)[0]))

    def test_full_choice(self):
        tree, _ = fixture()
        spec, keep, pruned = b.choose(tree, b.score_training(tree))
        self.assertTrue(keep[0].all())
        self.assertLessEqual(10*spec['spent'], spec['full'])
        self.assertGreater(spec['next']['bytes'], spec['remaining'])
        self.assertEqual(spec['spent'], b.sizes(pruned)['size'])

    def test_gates(self):
        def row():
            return dict(mean=dict.fromkeys(b.f56.ARMS, 0.),
                        probes={key: dict.fromkeys(b.f56.ARMS, 0.) for key in b.f54.PROBES})
        data = dict(full=row(), selected=row(), frequency=row())
        data['frequency']['mean'] = dict.fromkeys(b.f56.ARMS, .02)
        data['selected']['probes']['old-S']['Tree'] = .01
        self.assertTrue(b.decision(data)['passed'])
        data['frequency']['mean']['GS'] -= .0001
        data['selected']['probes']['old-S']['Tree'] += .0001
        verdict = b.decision(data)
        self.assertFalse(verdict['passed'])
        self.assertTrue(verdict['retention']['passed'])
        self.assertEqual(len(verdict['improvement']['failures']), 2)
        data['selected']['mean']['SG'] = .030001
        self.assertFalse(b.decision(data)['retention']['passed'])


if __name__ == '__main__':
    unittest.main()
