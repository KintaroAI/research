"""F127 synthetic tests. No training material required."""
from copy import deepcopy
import unittest

import numpy as np

import gradual_style as run
import gradual_score as report


class Arrangement(unittest.TestCase):
    def test_totals_and_input_order(self):
        flags = run.labels()
        np.testing.assert_array_equal(flags[:8192].reshape(8, 1024).sum(1), np.arange(32, 481, 64))
        self.assertFalse(flags[8192:].any())
        plain = np.arange(run.N)
        old = np.zeros_like(flags)
        old[:8192:4] = True
        ids = run.interleave(plain, old, flags)
        np.testing.assert_array_equal(ids[:4068], np.arange(4068))
        np.testing.assert_array_equal(ids[12260:], np.arange(12260, 16384))
        for mask in (True, False):
            np.testing.assert_array_equal(ids[4068:12260][flags[:8192] == mask],
                                          4068+np.flatnonzero(old[:8192] == mask))
        np.testing.assert_array_equal(np.sort(ids), plain)
        flags[-1] = True
        with self.assertRaises(AssertionError):
            run.interleave(plain, old, flags)

    def test_coverage_and_per_source_rows(self):
        flags = run.labels()
        p = report.periods(flags)
        for name in ('play', 'story'):
            positions = np.concatenate([p[name+str(i)] for i in range(8)])
            np.testing.assert_array_equal(positions, p[name])
        np.testing.assert_array_equal(p['play'][:256], p['first'])
        np.testing.assert_array_equal(p['play'][-256:], p['last'])
        self.assertEqual(run.TIMES, (0, 4068, 4324, 6116, 12260, 16384))

    def test_ecological_delay_and_reference_age(self):
        signals = np.ones((8192, 3))
        signals[127, 0] = 2.
        signals[128, 0] = 3.
        flags = np.zeros(12288, bool)
        flags[[0, 27, 28, 127, 128]] = True
        result = report.exposure(signals, flags, 4096)
        self.assertEqual(result, dict(delay=28, first=1, early=4, backup=4032, seen=2, saved_seen=0,
                                      peak=1., peak_at=128))
        result = report.exposure(signals, flags, 4097)
        self.assertEqual((result['seen'], result['saved_seen'], result['backup']), (3, 2, 4096))
        self.assertIsNone(report.exposure(signals, flags, None)['seen'])

    def test_diagnostic_path_includes_first_and_last_mix_rows(self):
        history = np.ones(16384)
        history[4068] = history[12259] = 33.
        history[12260] = 7777
        curve = report.signals(history)
        np.testing.assert_array_equal(curve[[0, -1]], np.array([[2, 1, 1]]*2))
        self.assertGreater(curve[32, 1], curve[32, 0])
        self.assertEqual(curve[31, 0], 2.)
        self.assertEqual(curve[32, 0], 1.)
        self.assertGreater(curve[32, 2], 1.)


class Criteria(unittest.TestCase):
    def setUp(self):
        d = {k: dict(pair=1.) for k in report.LIVE}
        baseline = dict(online=d, probes={str(i): deepcopy(d) for i in run.TIMES},
                        trigger=4196, cost=dict(targets=100))
        baseline['probes']['4068']['play']['pair'] += .04
        self.results = {k: deepcopy(baseline) for k in run.ARMS}
        self.results['Permanent']['cost']['targets'] += 1
        self.results['Single']['probes']['16384']['play']['pair'] += .04

    def test_deadline_and_quality_are_separate(self):
        self.assertTrue(report.decision(self.results, 10, None)['saved'])
        self.assertFalse(report.decision(self.results, 10, 821)['timely'])
        self.results['Permanent']['cost']['targets'] = 100
        self.assertFalse(report.decision(self.results, 10, None)['saved'])
        for t in (None, 4110, 4197):
            self.results['Rolling']['trigger'] = t
            verdict = report.decision(self.results, 43, None)
            self.assertTrue(verdict['quality'])
            self.assertFalse(verdict['passed'] or verdict['timely'])

    def test_each_live_period_and_retention(self):
        roll = self.results['Rolling']
        for k in report.LIVE:
            roll['online'][k]['pair'] = 1.031
            result = report.decision(self.results, 10, None)
            self.assertFalse(result['single'] or result['permanent'] or result['quality'])
            roll['online'][k]['pair'] = 1.
        roll['probes']['12260']['play']['pair'] = .96
        self.assertFalse(report.decision(self.results, 10, None)['retain'])
