"""Synthetic tests for F00069. No corpus access."""
import unittest
import numpy as np

import broad_change as bc


class TestBroad(unittest.TestCase):
    def setUp(self):
        self.a = np.full(129, ord('a'), np.uint8)
        self.b = np.frombuffer(b'ab'*64+b'a', np.uint8)

    def test_js_scale_and_missing_context(self):
        x = np.array([[2, 3], [1, 0], [0, 0], [0, 4]])
        y = np.array([[4, 6], [0, 3], [4, 0], [0, 0]])
        np.testing.assert_array_equal(bc.distances(x, y), [0, 3, 0, 0])
        np.testing.assert_array_equal(bc.distances(y, x), [0, 3, 0, 0])

    def test_drop_four(self):
        rows = np.zeros((3, 27))
        rows[1, :4] = [100, 200, 1, 2]
        rows[2] = 3
        np.testing.assert_array_equal(bc.scores(rows), [[0, 0], [303, 0], [81, 69]])

    def test_window_counts_and_first_eligible_row(self):
        d = bc.Alarm()
        for _ in range(1024):
            d.observe(self.a)
        self.assertEqual(d.t, 1024)
        np.testing.assert_array_equal(d.threshold, [0, 0])
        self.assertEqual(d.old[1, 1], 960*128)
        self.assertEqual(d.recent[1, 1], 64*128)
        self.assertEqual(d.first, [None, None])
        x = d.observe(self.b)
        self.assertTrue(x[1]>0)
        self.assertEqual(d.first, [1025, None])
        self.assertEqual(d.old[1, 1], 961*128)
        self.assertEqual(d.recent[1, 1], 63*128)
        self.assertEqual(d.recent[1, 2], 64)
        for _ in range(65):
            d.observe(self.b)
        self.assertEqual(d.old[1, 1], 1024*128)
        self.assertEqual(d.old[1, 2], 128)
        self.assertEqual(d.first, [1025, None])

    def test_calibration_and_strict_threshold(self):
        d = bc.Alarm()
        for _ in range(511):
            d.observe(self.a)
        np.testing.assert_array_equal(d.observe(self.b), np.zeros(27))
        self.assertIsNone(d.threshold)
        values = d.observe(self.b)
        self.assertTrue(values.max()>0)
        np.testing.assert_array_equal(d.peak, bc.scores(values))
        d.t = 1024
        d.track(np.array([1e5, 10.]))
        self.assertEqual(d.first, [None, None])
        np.testing.assert_array_equal(d.threshold, [1.5e5, 15.])
        d.t += 1
        d.track(d.threshold)
        self.assertEqual(d.first, [None, None])
        d.t += 1
        d.track(d.threshold+1)
        self.assertEqual(d.first, [1026, 1026])
        np.testing.assert_array_equal(d.threshold, [1.5e5, 15.])

    def test_relocation(self):
        src = dict(S=np.arange(6144), G=10000+np.arange(6144))
        main = bc.sequence(src, 'SG')
        sham = bc.sequence(src, 'SS')
        self.assertEqual(len(main), 6272)
        self.assertEqual(len(sham), 6144)
        np.testing.assert_array_equal(main[6144:], src['G'][:128])
        np.testing.assert_array_equal(sham[:3008], main[:3008])
        np.testing.assert_array_equal(sham[3008:6016], src['S'][3136:])
        np.testing.assert_array_equal(sham[6016:], src['S'][3008:3136])
        np.testing.assert_array_equal(np.sort(sham), src['S'])

    def test_prefix_causality_and_shape(self):
        a = bc.Alarm()
        with self.assertRaises(ValueError):
            a.observe(self.a[:128])
        with self.assertRaises(ValueError):
            a.observe(self.a.astype(float))
        xs = [self.a]*1025+[self.b]*130
        ys = xs[:1100]+[self.a]*55
        u = bc.run_case(np.stack(xs), False)
        v = bc.run_case(np.stack(ys), False)
        np.testing.assert_array_equal(u[1][:1100], v[1][:1100])
        self.assertFalse(np.array_equal(u[2][1100:], v[2][1100:]))
        self.assertEqual(u[0]['All']['first'], 1026)
        self.assertEqual(v[0]['Broad']['reason'], 'missed')


if __name__ == '__main__':
    unittest.main()
