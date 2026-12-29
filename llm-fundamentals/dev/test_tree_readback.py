"""Regression tests for the F161 descriptive paired block counts."""
import unittest

from tree_readback import compare_blocks


class TestReadback(unittest.TestCase):
    def test_different_directions_and_ties(self):
        x = [1.] * 128
        y = [1.25] * 80 + [.5] * 48
        z = [2.] * 30 + [1.] * 75 + [.5] * 23
        self.assertEqual(compare_blocks(x, y, z), dict(
            tree_ahead=30, erased_ahead=55, erasure_hurts=80,
            min_delta=-1., max_delta=.5))

    def test_require_aligned_positive_finite_blocks(self):
        x = [1.] * 128
        for bad in (x[1:], x+[1.], [0.]+x[1:], [float('nan')]+x[1:], [float('inf')]+x[1:]):
            for rows in ((bad, x, x), (x, bad, x), (x, x, bad)):
                with self.assertRaises(ValueError):
                    compare_blocks(*rows)


if __name__ == '__main__':
    unittest.main()
