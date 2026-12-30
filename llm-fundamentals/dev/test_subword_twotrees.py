"""F416 controls. Use only synthetic inputs on CPU."""
import unittest

import numpy as np

import hedge_probe
import twotrees_index as tree
import twotrees_probe as task

eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_duplicate(self):
        visits = np.array([[5, 3, 7, 5, 6, 4, 4, 0, 7]])
        score = np.array([[8, 8, -1, 8, 1, 2, 2, -2, -1]])
        eq(tree.rank(score, visits), [[3, 5, 4, 6]])
        eq(tree.rank(score[:, ::-1], visits[:, ::-1]), [[3, 5, 4, 6]])

    def test_identical(self):
        keys = np.ones((tree.SIZE, 128), dtype='f2')
        ix = tree.build(keys, 'Time', 0)
        q = keys[:1]
        nodes, leaves, best = tree.search(keys, {'Grouped': ix, 'Time': ix}, q, 'Dual')
        self.assertEqual(nodes.shape[1], 1022)
        self.assertEqual(leaves.shape[1], 192)
        eq(leaves[0, :96], leaves[0, 96:])
        eq(best, [[0, 1, 2, 3]])
        eq(tree.search(keys, {'Time': ix}, q, 'Time')[2], best)

    def test_budget(self):
        rng = np.random.default_rng(4163)
        keys = rng.normal(size=(tree.SIZE, 128)).astype('f2')
        a, b = [tree.build(keys, kind, 0) for kind in ('Time', 'Random')]
        permutation = np.random.default_rng(4161).permutation(tree.SIZE)
        eq(b[0].ravel(), permutation)
        self.assertFalse(np.array_equal(a[0], b[0]))
        trees = {'Time': a, 'Grouped': b, 'Random': a}
        q = keys[:8]
        for arm, kinds in tree.ARMS.items():
            path, leaf, final = tree.search(keys, trees, q, arm)
            self.assertEqual(path.shape, (8, 1022))
            self.assertEqual(leaf.shape, (8, 192))
            self.assertEqual(final.shape, (8, 4))
            self.assertTrue((np.diff(np.sort(final), axis=1) > 0).all())
            per = tree.bytes_per_bank(arm)
            actual = keys.nbytes + sum(x.nbytes for k in kinds for x in trees[k])
            self.assertEqual(per['total'], actual + tree.SIZE * 64 * 2)
            if len(kinds) == 2:
                eq(path[:, 512:514], path[:, :2])
            else:
                baseline = tree.prekey_index.search(trees[kinds[0]], keys, q, 64)
                for x, y in zip(baseline, (path, leaf, final), strict=True):
                    eq(x, y)
        self.assertEqual(hedge_probe.positions(np.array([True, False]), 'Soft'), 2 * (920 + 191 + 127))

    def test_boundary(self):
        def check(p, m=0, lp=.0001, lm=-.0005, floor=True):
            return task.check(dict(present=dict(estimate=p, ci95=[lp, .01]),
                                   missing=dict(estimate=m, ci95=[lm, .01])), floor)
        self.assertEqual(check(.001), 'success')
        self.assertEqual(check(.00099), 'negative')
        self.assertEqual(check(.00099, floor=False), 'success')
        self.assertEqual(check(0, floor=False), 'negative')
        self.assertEqual(check(.001, m=-.001), 'negative')
        self.assertEqual(check(.001, lp=0), 'inconclusive')
        self.assertEqual(check(.001, lm=-.001), 'inconclusive')
        self.assertEqual(task.verdict(['negative', 'inconclusive']), 'negative')

    def test_causal(self):
        rng = np.random.default_rng(4164)
        a, b = rng.uniform(0, 14, size=(2, 5, 32))
        take = np.arange(5) % 2 == 0
        f, w = hedge_probe.mix(a, b, take, 'Soft')
        eq(w[:, 0], np.where(take, .75, .0625))
        a[:, 10:] = 1
        g, v = hedge_probe.mix(a, b, take, 'Soft')
        eq(f[:, :10], g[:, :10])
        eq(w[:, :11], v[:, :11])
        self.assertFalse(np.array_equal(w, v))


if __name__ == '__main__':
    unittest.main()
