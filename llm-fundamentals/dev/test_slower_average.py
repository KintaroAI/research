import unittest

import slower_average as a


class Slower(unittest.TestCase):
    def test_lifetime(self):
        ref=a.ordered.fast.rc
        expected=ref.RATE
        for half in (32,128):
            with a.average_rate(half) as value:
                self.assertEqual(value,ref.RATE)
                self.assertAlmostEqual((1-value)**half,.5,places=12)
                self.assertEqual(half==128,(1-value)**83>.5)
            self.assertEqual(expected,ref.RATE)

    def test_restores(self):
        ref=a.ordered.fast.rc
        expected=ref.RATE
        with self.assertRaises(RuntimeError):
            with a.average_rate(128):
                raise RuntimeError
        self.assertEqual(ref.RATE,expected)
        with self.assertRaises(ValueError):
            with a.average_rate(0):
                pass
