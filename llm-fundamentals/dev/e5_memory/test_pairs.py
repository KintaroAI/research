import unittest
import numpy as np

from recsa_partition import examples, levels
from .flat import Flat
from .pairs import Pairs, select


class Bank:
    def get(self, x, query=False):
        return x


class PairTest(unittest.TestCase):
    def test_leaf_order(self):
        self.assertEqual(examples(), 3)
        rng = np.random.default_rng(614)
        for n in [2, 3, 17, 20, 31, 256, 267, 513]:
            x = rng.integers(0, 3, (n, 7)).astype("f4")
            path, rows = levels(x, "Group", 610, order_only=True)
            self.assertEqual(path, [])
            np.testing.assert_array_equal(rows, levels(x, "Group", 610)[1])

    def test_ties(self):
        rng = np.random.default_rng(614)
        for n in [0, 1, 8, 9, 13, 200]:
            for width in [1, 2, 8, 10]:
                scores, first = rng.integers(0, 3, n), rng.permutation(n)
                expected = np.lexsort((first, -scores))[:width]
                np.testing.assert_array_equal(np.sort(select(scores, first, width)), np.sort(expected))

    def test_membership_cutoffs_and_full_access(self):
        x = np.eye(40, 768, dtype="f4")
        for arm in ("Time", "Group"):
            snap, full, flat = Pairs(Bank(), arm), Pairs(Bank(), arm, 64), Flat(Bank())
            self.assertEqual(snap.ask(x[:1], 4), dict(ranking=[], reads=0, candidates=0))
            for n in range(1, 36):
                for system in [snap, full, flat]:
                    system.observe(x[[n % 20]])
                    system.flush()
                self.assertEqual(len(snap.summaries), (n+1)//2)
                np.testing.assert_array_equal(np.sort(snap.order), np.arange(n))
                for q in [x[[n % 20]], x[[0]], x[[-1]]]:
                    want = flat.ask(q, 4)["ranking"]
                    self.assertEqual(full.ask(q, 4)["ranking"], want)
                    got = snap.ask(q, 4)
                    self.assertEqual(got["reads"], (n+1)//2 + got["candidates"])
                    self.assertTrue(all(1 <= i <= n for i in got["ranking"]))
                    if n <= 16:
                        self.assertEqual(got["ranking"], want)
                    else:
                        self.assertIn(got["candidates"], (15,16))

    def test_duplicate_owners_and_tail(self):
        x = np.eye(5, 768, dtype="f4")
        s = Pairs(Bank(), "Time")
        for group in ([0, 1, 2], [2], [3]):
            s.observe(x[group])
        s.flush()
        np.testing.assert_allclose(s.summaries[0], (x[0] + x[1]) / np.sqrt(2))
        np.testing.assert_array_equal(s.summaries[-1], x[3])
        self.assertEqual(s.ask(x[[2]], 4)["ranking"], [1, 2, 3])
        self.assertEqual(s.ask(x[[3]], 4)["ranking"], [3, 1, 2])

    def test_damaged_summary(self):
        x = np.eye(32, 768, dtype="f4")
        for arm in ("Time", "Group"):
            s = Pairs(Bank(), arm)
            for i in range(len(x)):
                s.observe(x[[i]])
            s.flush()
            i = s.first.argmax()
            target = s.order[2*i]
            self.assertEqual(s.ask(x[[target]], 4)["ranking"][0], target + 1)
            s.summaries[:] = np.roll(s.summaries, 1, axis=0)
            self.assertNotIn(target + 1, s.ask(x[[target]], 4)["ranking"])
            np.testing.assert_array_equal(s.keys, x)
