import unittest
import numpy as np

from recsa_partition import examples
from .flat import Flat
from .tree import Tree


class Bank:
    def get(self, rows, query=False):
        return rows


class TreeTest(unittest.TestCase):
    def test_partition(self):
        self.assertEqual(examples(), 3)

    def test_visibility_exhaustive_and_counts(self):
        rng = np.random.default_rng(613)
        data = rng.normal(size=(70, 768)).astype("f4")
        data /= np.linalg.norm(data, axis=-1, keepdims=True)
        for arm in ("Group", "Time"):
            flat = Flat(Bank())
            full = Tree(Bank(), arm, 200)
            tree = Tree(Bank(), arm)
            for n in (0, 1, 2, 3, 7, 10, 15, 16, 17, 18, 31, 32, 33, 65):
                for system in (flat, tree, full):
                    if n:
                        for i in range(len(system.records), n):
                            system.observe(data[[i % 40]])
                        system.flush()
                for q in (data[[0]], data[[n]], np.zeros((1, 768), dtype="f4")):
                    original = flat.ask(q, 4)["ranking"]
                    exact = full.ask(q, 4)
                    self.assertEqual(exact["ranking"], original)
                    self.assertEqual(exact["candidates"], n)
                    actual = tree.ask(q, 4)
                    if n <= 16:
                        self.assertEqual(actual["ranking"], original)
                    self.assertLessEqual(actual["reads"], 16*max(1, (n-1).bit_length()))
                    self.assertTrue(all(1 <= x <= n for x in actual["ranking"]))
                    if n in (16, 32):
                        self.assertEqual(actual["reads"], {16:30, 32:46}[n])
                    if not q.any():
                        self.assertEqual(actual["ranking"], original)

    def test_multiple_windows_and_duplicate_addresses(self):
        a, b, c = np.eye(3, 768, dtype="f4")
        for arm in ("Group", "Time"):
            tree = Tree(Bank(), arm)
            for x in ([b, c, a], [a, a], [b], [c]):
                tree.observe(np.stack(x))
            tree.flush()
            self.assertEqual(tree.ask([a], 4)["ranking"], [1, 2, 3, 4])
            self.assertEqual(tree.ask([c], 4)["ranking"], [1, 4, 2, 3])
            self.assertEqual(tree.ask([c], 4)["candidates"], 7)

    def test_permuting_summary_destroys_the_hit(self):
        # Thirty-two distinct singleton keys form sixteen competing pairs.
        # The target's parent is the unique highest scoring summary.
        for arm in ("Group", "Time"):
            tree = Tree(Bank(), arm)
            x = np.eye(32, 768, dtype="f4")
            for row in x:
                tree.observe(row[None, :])
            tree.flush()
            # Choose the parent that would lose a tie. Group can pair
            # address 32 with an early address, retaining it on a tie.
            parent = np.argmax(tree.first[-2])
            target = tree.order[tree.path[-1][0][parent, 0]]
            q = x[[target]]
            self.assertEqual(tree.ask(q, 4)["ranking"][0], target + 1)
            summaries = tree.path[-2][1]
            before = tree.keys.copy()
            summaries[:] = np.roll(summaries, 1, axis=0)
            self.assertNotIn(target + 1, tree.ask(q, 4)["ranking"])
            np.testing.assert_array_equal(tree.keys, before)


if __name__ == "__main__":
    unittest.main()
