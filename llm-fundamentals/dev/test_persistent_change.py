"""Test F00071's clock, uninterrupted runs, data access and control streams."""
import unittest

import numpy as np

import persistent_change as pc


class TestPersistent(unittest.TestCase):
    def test_clock_and_ties(self):
        base = np.full(129, ord('a'), np.uint8)
        novel = np.frombuffer(b'abcde'*25+b'abcd', np.uint8)
        a, b = pc.Alarm('All'), pc.Alarm('Broad')
        for detector in (a, b):
            for _ in range(1024):
                detector.observe(base)
            self.assertEqual(detector.t, 1024)
            np.testing.assert_array_equal(detector.base.threshold, [0., 0.])
            detector.observe(base)  # Exact ties at zero never start a run.
            np.testing.assert_array_equal(detector.streak, [0, 0])
            for _ in range(31):
                detector.observe(novel)
                self.assertIsNone(detector.first)
            self.assertEqual(detector.t, 1056)
            self.assertEqual(detector.streak[0], 31)
            detector.observe(novel)
        self.assertEqual(a.first, 1057)
        self.assertIsNone(b.first)
        self.assertEqual(a.firsts, b.firsts)
        with self.assertRaises(ValueError):
            pc.Alarm('unknown')

    def test_reset_no_backdating(self):
        alarm = pc.Alarm()
        alarm.base.t = 1024
        for row in range(1,97):
            alarm.base.t += 1
            alarm._advance([row != 32, row != 1])
            self.assertEqual(alarm.firsts[0], None if row < 64 else 1088)
            self.assertEqual(alarm.firsts[1], None if row < 33 else 1057)

    def test_outcomes(self):
        for t, reason in ((None,'missed'),(6144,'premature'),(6145,'straddled'),
                          (6175,'straddled'),(6176,'detected'),(6272,'detected'),(6273,'late')):
            self.assertEqual(pc.outcome(t, False, 6144), reason)
            self.assertEqual(pc.outcome(t, True, 6144), 'false' if t else 'quiet')

    def test_fresh(self):
        sources = {k: 10000*i+np.arange(1025,7297) for i,k in enumerate('SG')}
        np.testing.assert_array_equal(pc.combine(sources, 'shifted', 'SS'), sources['S'])
        sg = pc.combine(sources, 'shifted', 'SG')
        np.testing.assert_array_equal(sg[:6144], sources['S'][:6144])
        np.testing.assert_array_equal(sg[6144:], np.arange(17169,17297))

    def test_prefix_invariance(self):
        base = np.full(129, ord('a'), np.uint8)
        different = np.frombuffer(b'ab'*64+b'a', np.uint8)
        x = np.stack([base]*1024+[different]*180)
        y = np.stack([base]*1024+[different]*40+[base]*140)
        _, left = pc.detect(x, False)
        _, right = pc.detect(y, False)
        for k in left:
            np.testing.assert_array_equal(left[k][:1064], right[k][:1064])
        self.assertFalse(np.array_equal(left['scores'][1064:], right['scores'][1064:]))
        self.assertEqual(left['streaks'][1055, 0], 32)


if __name__ == '__main__':
    unittest.main()
