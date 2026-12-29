"""Hand-computed search examples, uneven prefixes and partition checks."""
import unittest

import numpy as np

from search_scalar import reference


class PrefixSearch(unittest.TestCase):
    def test_pruning_and_late_sibling(self):
        # First two pairs average 5 and 6. Beam one loses the peak at 0.
        # The fifth leaf first participates at width one.
        keys = np.array([[10], [0], [6], [6], [7]])
        self.assertEqual(reference([1], keys, 4, "Mean", 1, 1),
                         ([2], [(0, 2), (3, 4)]))
        self.assertEqual(reference([1], keys, 5, "Mean", 1, 1),
                         ([4], [(0, 2), (2, 3), (3, 4)]))
        self.assertEqual(reference([1], keys, 5, "Bound", 1, 1),
                         ([0], [(2, 4), (4, 5), (1, 2)]))

    def test_rankers(self):
        # The second leaf has a different maximizing key in each coordinate.
        keys = np.array([[5, -5], [5, -5], [8, 0], [0, -8]])
        self.assertEqual(reference([1, -1], keys, 4, "Bound", 2)[0], [1, 0])
        self.assertEqual(reference([1, -1], keys, 4, "Mean", 2)[0], [0, 1])
        self.assertEqual(reference([1, -1], keys, 4, "Rotated", 2)[0], [1, 0])

    def test_unequal_prefixes(self):
        rng = np.random.default_rng(174)
        keys, q = rng.normal(size=(99, 5)), rng.normal(size=5)
        for leaves in range(34):
            cut = leaves * 3
            padded = keys.copy()
            padded[cut:] = np.nan
            for method in ("First", "Recent", "Mean", "Bound", "Rotated"):
                kept, rejected = reference(q, padded, cut, method, 3)
                self.assertEqual((kept, rejected), reference(q, keys[:cut], cut, method, 3))
                self.assertEqual(len(kept), min(leaves, 4))
                if method == "First":
                    self.assertEqual(kept, list(range(leaves))[:4])
                if method == "Recent":
                    self.assertEqual(kept, list(reversed(range(leaves)))[:4])
                intervals = rejected + [(3*i, 3*i+3) for i in kept]
                self.assertEqual(sorted(j for a, b in intervals for j in range(a, b)),
                                 list(range(cut)))

    def test_invalid_cut(self):
        with self.assertRaises(ValueError):
            reference([1], np.ones((64, 1)), 33, "Mean")


if __name__ == "__main__":
    unittest.main()
