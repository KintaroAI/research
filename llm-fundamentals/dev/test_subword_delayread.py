"""F486. Temporal windows, exclusion checks, forced-address and decision controls."""
import unittest
import numpy as np

import delayread_data as data
import delayread_test as verdict
import delayread_score as score
import test_subword_silence


class DelayedTests(unittest.TestCase):
    def test_windows(self):
        source = np.arange(224)[None]
        for gap in data.GAPS:
            x = data.windows(source, gap)[0]
            np.testing.assert_array_equal(x, np.r_[0:64, 64+gap:128+gap])
        np.testing.assert_array_equal(data.windows(source, 0)[:, 96:], data.windows(source, 32)[:, 64:96])

    def test_exclusion(self):
        v = data.Unique(set())
        src = np.arange(224, dtype='<u2')
        self.assertTrue(v.accept(src))
        self.assertFalse(v.accept(src))
        other = src+512
        other[16:32] = src[160:176]
        self.assertFalse(v.accept(other))
        other = src+512
        other[96:112] = src[48:64]
        self.assertFalse(v.accept(other))
        self.assertTrue(v.accept(src+512))
        self.assertFalse(v.accept(src[72:136]))

    def test_inject(self):
        x = np.tile(np.arange(8), (9, 1))
        fixed = score.inject(x, np.arange(9))
        np.testing.assert_array_equal(x[:8], fixed[:8])
        np.testing.assert_array_equal(fixed[-1], [0, 1, 2, 3, 4, 5, 6, 8])
        tied = np.zeros((9, 8, 32, 2))
        slots, gap = score.cache.choose(fixed, tied)
        np.testing.assert_array_equal(slots, np.zeros(9))
        np.testing.assert_array_equal(gap, np.zeros(9))

    def test_decisions(self):
        verdict.controls()

    def test_trust(self):
        test_subword_silence.tests()


if __name__ == '__main__':
    unittest.main()
