"""Structural and differential tests of the causal address index."""
import random
import unittest

from memory_avl import Archive


class TestArchive(unittest.TestCase):
    def test_bounds(self):
        a = Archive()
        self.assertTrue(a.validate())
        self.assertIsNone(a.before(3, 0))
        self.assertEqual((a.last_visits, a.height), (0, 0))
        for stamp in (-5, 0, 8, 30):
            a.add(3, stamp)
        a.add(1, 31)
        a.add(5, 32)
        for cutoff, answer in [(-6, None), (-5, -5), (0, 0), (7, 0), (8, 8), (100, 30)]:
            self.assertEqual(a.before(3, cutoff), answer)
        self.assertIsNone(a.before(1, 30))
        self.assertIsNone(a.before(4, 40))
        for invalid in (32, 31, 33.5):
            with self.assertRaises(ValueError):
                a.add(6, invalid)
        self.assertEqual(a.size, 6)
        self.assertTrue(a.validate())

    def test_rotation_and_visit_counts(self):
        for keys, rotations in [((1, 2, 3), 1), ((3, 2, 1), 1),
                                ((1, 3, 2), 2), ((3, 1, 2), 2)]:
            a = Archive()
            for t, k in enumerate(keys):
                a.add(k, t)
                self.assertEqual(a.last_visits, t)
            self.assertTrue(a.validate())
            self.assertEqual((a.rotations, a.height), (rotations, 2))
            for k in keys:
                self.assertEqual(a.before(k, keys.index(k)), keys.index(k))
                self.assertEqual(a.last_visits, 1 if k == 2 else 2)

    def test_monotone_and_repeated_keys(self):
        for repeated in (False, True):
            a = Archive()
            for t in range(4096):
                height = a.height
                a.add(0 if repeated else t, t)
                self.assertLessEqual(a.last_visits, height)
                self.assertLessEqual(a.height, 2 * a.size.bit_length())
            for t in range(4096):
                self.assertEqual(a.before(0 if repeated else t, t), t)
                self.assertLessEqual(a.last_visits, a.height)
            self.assertEqual(a.size, 4096)
            self.assertTrue(a.validate())

    def test_interleaved(self):
        rng = random.Random(597)
        a = Archive()
        rows = []
        for i in range(1024):
            key = (rng.randrange(6), rng.randrange(5))
            stamp = 3*i
            rows.append((key, stamp))
            a.add(key, stamp)
            for _ in range(3):
                probe = (rng.randrange(7), rng.randrange(5))
                cutoff = rng.randrange(-4, stamp+8)
                expected = next((t for k, t in reversed(rows) if k == probe and t <= cutoff), None)
                self.assertEqual(a.before(probe, cutoff), expected)
                self.assertLessEqual(a.last_visits, a.height)
            if i % 31 == 0:
                self.assertTrue(a.validate())
        self.assertEqual(a.size, len(rows))
        self.assertTrue(a.validate())


if __name__ == "__main__":
    unittest.main()
