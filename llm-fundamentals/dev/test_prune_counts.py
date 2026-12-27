import unittest

import numpy as np

import prune_counts as p


def fixture():
    r = np.random.default_rng(2756)
    x = r.integers(0, 27, size=(500, 9), dtype=np.int64)
    x[1:5, :8] = x[0, :8]
    x[1:5, 8] = np.arange(4)
    tree = p.st.Tree()
    tree.train(x)
    return tree, x


class TestPruning(unittest.TestCase):
    def test_minimal_cutoff(self):
        tree, _ = fixture()
        pick = p.choose(tree)
        self.assertLessEqual(pick['selected_bytes'], pick['budget'])
        self.assertGreater(pick['previous_bytes'], pick['budget'])
        self.assertLessEqual(pick['depth_bytes'], pick['budget'])
        self.assertGreater(pick['next_bytes'], pick['budget'])
        for cutoff in range(1, 10):
            pruned = p.prune(tree, cutoff)
            self.assertEqual(sum(x.nbytes for x in pruned.records().values()),
                             p.packed_size(tree, cutoff))

    def test_context_is_atomic(self):
        full, _ = fixture()
        pruned = p.prune(full, cutoff=5)
        level = pruned.levels[8]
        self.assertEqual(len(level['contexts']), 1)
        self.assertEqual(level['total'][0], 5)
        self.assertGreaterEqual(level['distinct'][0], 4)
        self.assertEqual(level['freq'].sum(), 5)
        for name, data in full.levels[0].items():
            np.testing.assert_array_equal(data, pruned.levels[0][name])
            self.assertFalse(np.shares_memory(data, pruned.levels[0][name]))

    def test_missing_depths_fall_back(self):
        full, rows = fixture()
        np.testing.assert_array_equal(p.predict(full, rows)[0],
                                      p.cautious.cautious(full).score(rows)['tree8'])
        root = p.prune(full, depth=0)
        a, depth, counts = p.predict(root, rows)
        np.testing.assert_array_equal(depth, 0)
        np.testing.assert_array_equal(counts, 0)
        for i in range(6):
            answer = rows[i,8]
            hits = int((rows[:,8] == answer).sum())
            kinds = len(set(rows[:,8]))
            self.assertAlmostEqual(a[i], -np.log2((hits+8*kinds/27)/(len(rows)+8*kinds)))

    def test_rare_definition(self):
        f = np.array([0, 1, 2, 3, 4, 7, 8, 20, 7, 1])
        np.testing.assert_array_equal(p.support(f), [0,1,2,2,3,3,4,4,3,1])

    def test_every_limit(self):
        def result():
            return dict(mean={a:0. for a in p.ARMS},
                        probes={k:{a:0. for a in p.ARMS} for k in p.f54.PROBES})
        tests = {'full':result(), 'selected':result()}
        tests['selected']['mean']['Tree'] = .03
        tests['selected']['probes']['end-G']['SG'] = .05
        self.assertTrue(p.decision(tests)['passed'])
        tests['selected']['mean']['Tree'] += .0001
        tests['selected']['probes']['end-G']['SG'] += .0001
        self.assertEqual(len(p.decision(tests)['failures']), 2)


if __name__ == '__main__':
    unittest.main()
