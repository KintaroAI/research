"""F00061. Synthetic checks of the online API, timing and prefix consistency."""
from copy import deepcopy
import unittest

import numpy as np

import all_phases as m


class TestAlarm(unittest.TestCase):
    def setUp(self):
        self.a = np.full(129, 97, dtype=np.uint8)
        self.b = np.frombuffer(b'ab'*64 + b'a', dtype=np.uint8)

    def test_api(self):
        detector = m.Alarm()
        for bad in (self.a.tolist(), self.a[None], self.a[:128], self.a.astype(int), self.a-32):
            with self.assertRaises(ValueError):
                detector.observe(bad)
            self.assertEqual(detector.t, 0)
        for _ in range(128):
            self.assertEqual(detector.observe(self.a), 0.)
        self.assertIsNone(detector.first)
        old = detector.counts.copy()
        self.assertAlmostEqual(detector.observe(self.b), 0.)
        self.assertEqual(detector.active, 1)
        self.assertAlmostEqual(detector.cost, 64*(np.log2(27)+np.log2(32768+27)))
        self.assertAlmostEqual(float(detector.copies[0].sum()), 512+128)
        np.testing.assert_array_equal(detector.counts, old + m.f60.pairs(self.b))
        self.assertIsNone(detector.first)
        self.assertGreater(detector.observe(self.b), 64.)
        self.assertEqual(detector.first, 130)
        self.assertIsInstance(detector.first, int)

    def test_refreshed_before_row_17(self):
        detector = m.Alarm()
        for _ in range(128):
            detector.observe(self.a)
        gain = []
        for i in range(1, 70):
            score = detector.observe(self.b)
            self.assertEqual(score, max(detector.total[:detector.active]))
            gain.append(score)
            self.assertEqual(detector.active, min(16, i))
            for lane in range(detector.active):
                age = (i-1-lane) % 16 + 1
                self.assertAlmostEqual(detector.copies[lane].sum(), 512+128*age)
                if age == 1:
                    self.assertAlmostEqual(detector.total[lane], 0.)
        self.assertLess(gain[-1], max(gain))
        self.assertEqual(detector.first, 130)

    def test_old_slots_and_future(self):
        rng = np.random.default_rng(75)
        x = rng.integers(97, 123, (262, 129), dtype=np.uint8)
        first = m.Alarm()
        a = m.rows_seen(first, x[:209])
        fork = deepcopy(first)
        t = np.vstack((a, m.rows_seen(first, x[209:])))
        other = np.vstack((a, m.rows_seen(fork, np.full_like(x[209:], 97))))
        self.assertFalse(np.array_equal(t[209:], other[209:]))
        old = m.f60.Alarm()
        np.testing.assert_array_equal(t[:, m.ORIGINAL], [old.observe(row) for row in x])
        np.testing.assert_array_equal(m.rows_seen(m.Alarm(), x), t)
        np.testing.assert_array_equal(m.rows_seen(m.Alarm(), np.vstack((x[:209], x[209:]*0+97))), other)

    def test_decision(self):
        x = np.zeros(256)
        x[222] = 64.
        self.assertIsNone(m.summary(x, 224)['first'])
        for step, delay, ok in [(223, -1, False), (224, 0, False), (225, 1, True), (256, 32, True)]:
            y = x.copy()
            y[step-1] = 64.0000001
            observed = m.summary(y, 224)
            self.assertEqual(observed['delay'], delay)
            self.assertEqual(observed['passed'], ok)

    def test_independent(self):
        from check_all_phases import independent
        rng = np.random.default_rng(61)
        x = rng.integers(97, 123, (330, 129), dtype=np.uint8)
        x[300:] = self.a
        detector = m.Alarm()
        actual = m.rows_seen(detector, x)
        expected = independent(x)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        self.assertEqual(detector.first, int(np.flatnonzero(expected[:, -1] > 64)[0]) + 1)

    def test_schedules(self):
        for group in ('original', 'shifted', 'ordered', 'stories'):
            self.assertEqual(m.schedule(group), m.f60.case(group))
        for seed in (2781, 2791):
            self.assertEqual(m.schedule('confirm'+str(seed)), (seed, ('SG', 'GS'), range(1)))


if __name__ == '__main__':
    unittest.main()
