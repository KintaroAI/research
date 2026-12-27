"""Synthetic F00066 tests. No training corpus is loaded."""
import unittest
import numpy as np
import delayed_check as dc
from check_delayed_check import reconstruct


class TestDelayed(unittest.TestCase):
    def setUp(self):
        self.a = np.full(129, 97, dtype=np.uint8)
        self.b = np.frombuffer(b'ab'*64+b'a', np.uint8)

    def test_exact_gap_and_latched_confirmation(self):
        d = dc.Alarm()
        for _ in range(128):
            d.observe(self.a)
        for _ in range(32):
            birth, seen = d.observe(self.b)
        self.assertEqual(birth, 129)
        self.assertEqual(seen, [])
        self.assertEqual(d.live.first, 130)
        self.assertIsNone(d.first)
        snap = d.pending[129]
        np.testing.assert_array_equal(snap.slow, d.live.counts)
        np.testing.assert_array_equal(snap.fast, d.live.copies[0])
        slow, fast = snap.slow.copy(), snap.fast.copy()
        for _ in range(32):
            self.assertEqual(d.observe(self.a)[1], [])
        for _ in range(31):
            self.assertEqual(d.observe(self.b)[1][0][0], 129)
            self.assertIsNone(d.first)
        self.assertGreater(snap.total, 64.)
        self.assertEqual(d.live.t, 223)
        self.assertGreater(d.observe(self.b)[1][0][1], 64.)
        self.assertEqual(d.first, 224)
        self.assertNotIn(129, d.pending)
        self.assertFalse(np.array_equal(d.live.counts, slow))
        np.testing.assert_array_equal(snap.slow, slow)
        np.testing.assert_array_equal(snap.fast, fast)
        d.observe(self.a)
        self.assertEqual(d.first, 224)

    def test_ever_above_and_strict_final_limit(self):
        d = dc.Alarm()
        for _ in range(129):
            d.observe(self.a)
        d.live.savings[0] = 65.
        d.observe(self.a)
        d.live.savings[0] = -1000.
        for _ in range(30):
            d.observe(self.a)
        self.assertIn(129, d.pending)
        self.assertLess(d.live.savings[0], 64.)
        for _ in range(63):
            d.observe(self.a)
        d.pending[129] = dc.Frozen(d.live.counts.copy(), d.live.counts.copy(), 64.)
        self.assertEqual(d.observe(self.b)[1][0], (129, 64.))
        self.assertIsNone(d.first)

    def test_recount_and_independence(self):
        data = np.array([self.a]*128+[self.b]*32+[self.a]*32+[self.b]*32)
        alt = data.copy()
        alt[160:192] = self.b
        detector, measured = dc.trace(data)
        other, alternative = dc.trace(alt)
        np.testing.assert_array_equal(measured['later'][128], alternative['later'][128])
        self.assertEqual(detector.first, other.first)
        self.assertFalse(np.array_equal(detector.live.counts, other.live.counts))
        expected, candidates = reconstruct(data)
        for k, v in expected.items():
            np.testing.assert_allclose(measured[k], v, rtol=0, atol=1e-7)
        self.assertEqual(candidates[0]['status'], 'confirmed')
        self.assertTrue(all(r['status']=='pending' for r in candidates[1:]))
        np.testing.assert_array_equal(measured['learning'], dc.f63.track(dc.f63.Alarm(), data))

    def test_causality_and_shape(self):
        with self.assertRaises(ValueError):
            dc.Alarm().observe(self.a[:-1])
        data = np.array([self.a]*128+[self.b]*100)
        alt = data.copy()
        alt[223:] = self.a
        _, original = dc.trace(data)
        _, other = dc.trace(alt)
        np.testing.assert_array_equal(original['learning'][:223], other['learning'][:223])
        np.testing.assert_array_equal(original['later'][128, :31], other['later'][128, :31])
        self.assertNotEqual(original['later'][128, -1], other['later'][128, -1])

    def test_decision(self):
        def case(birth):
            return dict(birth=birth, deadline=birth+95, crossing=birth+4, status='confirmed')
        for birth, reason in [(6049,'premature'),(6050,'late_false'),(6144,'late_false'),
                              (6145,'detected'),(6177,'detected')]:
            result = dc.judge(6144, 6272, [case(birth)])
            self.assertEqual(result['reason'], reason)
            self.assertEqual(result['passed'], reason == 'detected')
        late = dc.judge(6144, 6272, [case(6144), case(6145)])
        self.assertEqual(late['first_new'], 6240)
        self.assertFalse(late['passed'])
        self.assertEqual(dc.judge(6144, 6272, [])['reason'], 'missed')


if __name__ == '__main__':
    unittest.main()
