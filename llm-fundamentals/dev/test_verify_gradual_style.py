"""Independent F127 audit tests using numbered rows and controlled forecasts."""
from copy import deepcopy
import unittest

import numpy as np

import verify_gradual_style as check


class Review(unittest.TestCase):
    def test_hold_within_source_order_and_original_replacements(self):
        flags = np.zeros(12288, bool)
        flags[1:8192:4] = True
        stream = np.zeros((16384, 129), np.uint8)
        stream[:, 1] = np.arange(16384)//256
        stream[:, 2] = np.arange(16384)%256
        plain = stream.copy()
        plain[4068+np.flatnonzero(flags), 0] = 1
        old = dict(fresh_labels=flags, Fresh=stream, Control=plain, tests=None)
        rows = check.expected(old)
        s = np.flatnonzero(rows['labels'])+4068
        np.testing.assert_array_equal(np.flatnonzero(rows['Control'][:, 0]), s)
        np.testing.assert_array_equal(rows['Gradual'][s], stream[4068+np.flatnonzero(flags)])
        np.testing.assert_array_equal(rows['Gradual'][12260:], stream[12260:])
        plain[4068, 0] = 1
        with self.assertRaises(AssertionError):
            check.expected(old)

    def test_threshold_stops_and_snapshot_is_prior_block(self):
        raw = np.zeros((16384, 128, 2), np.float32)
        raw[4000, :32, 0] = 100
        raw[4096, 32:, 0] = check.LN2*32
        flags = np.zeros(12288, bool)
        flags[[11, 26, 28, 100]] = True
        info, curve = check.exposure(raw, 4097, flags)
        self.assertEqual(info['peak_at'], 29)
        self.assertAlmostEqual(info['peak'], 1.)
        self.assertEqual((info['seen'], info['saved_seen']), (3, 2))
        self.assertEqual(curve.shape, (8192, 3))
        with self.assertRaises(AssertionError):
            check.exposure(raw, 4096, flags)

    def test_no_crossing_on_constant_signal(self):
        raw = np.zeros((16384, 128, 2), np.float32)
        flags = np.zeros(12288, bool)
        flags[:8192:4] = True
        info, signal = check.exposure(raw, None, flags)
        self.assertFalse(signal.any())
        self.assertEqual((info['early'], info['first']), (32, 1))
        self.assertIsNone(info['delay'])
        self.assertIsNone(info['backup'])

    def test_no_credit_for_late_success_or_a_bad_return(self):
        start = {k: {'pair': 1.} for k in ('mix', 'story', 'play', 'return')}
        arm = dict(online=start, probes={str(n): deepcopy(start) for n in check.POINTS},
                   trigger=4197, cost={'targets': 9})
        arm['probes']['4068']['play']['pair'] = 1.03
        arms = {k: deepcopy(arm) for k in check.CANDIDATES}
        arms['Single']['probes']['16384']['play']['pair'] = 1.03
        arms['Permanent']['cost']['targets'] = 10
        gate = check.verdict(arms, None, 3)
        self.assertTrue(gate['quality'])
        self.assertFalse(gate['timely'] or gate['passed'] or gate['saved'])
        arms['Rolling']['trigger'] = 4196
        self.assertTrue(check.verdict(arms, None, 3)['saved'])
        arms['Rolling']['online']['return']['pair'] += .031
        self.assertFalse(check.verdict(arms, None, 3)['quality'])
