"""Synthetic checks for the F136 replay and its independent audit."""
import copy
import unittest

import numpy as np

from verify_wake_style import audit_page, audit_passage
from wake_style_page import page
from wake_style import LOG, describe, replay, summarize


class WakeTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((1, 128, 2), np.float64)

    def checked(self):
        before = self.x.copy()
        results = replay(self.x)
        np.testing.assert_array_equal(self.x, before)
        audit_passage(self.x[0], results[:, 0])
        return results[:, 0]

    def test_ties(self):
        self.x.fill(LOG)
        results = self.checked()
        np.testing.assert_array_equal(results['kept'], [-1, -1, 0, 0, 0])
        np.testing.assert_array_equal(results['forecasts'], [256, 256, 160, 182, 128])
        np.testing.assert_allclose(results['bpc'], 1)
        self.assertFalse(results['wrong'].any())

    def test_exact_crossing(self):
        self.x[0, 32, 1] = 8*LOG
        row = self.checked()[1]
        self.assertEqual((row['dual'], row['forecasts'], row['kept']), (1, 161, 0))
        self.assertAlmostEqual(96*row['bpc'], 1-np.log2(1+1/256))

    def test_reversal_after_first_opposing_lead(self):
        self.x[0, 1, 0] = 1
        self.x[0, 32, 1] = 9*LOG
        self.x[0, 40, 0] = 18*LOG
        row = self.checked()[1]
        self.assertEqual((row['dual'], row['kept']), (9, 1))

    def test_disagreement(self):
        self.x[0, 32:, 0] = LOG
        rows = self.checked()
        self.assertEqual(rows[1]['dual'], 96)
        self.assertEqual(rows[3]['kept'], 1)
        self.assertAlmostEqual(rows[0]['bpc'], rows[1]['bpc'])

    def test_last_observation(self):
        self.x[0, -1, 1] = 12
        row = self.checked()[1]
        self.assertEqual((row['forecasts'], row['kept']), (256, -1))

    def test_no_peeking(self):
        self.x[0, 32, 1] = 9
        row = self.checked()[1]
        self.x[0, -1, 0] = 20
        new = self.checked()[1]
        for key in ('dual', 'kept', 'forecasts'):
            self.assertEqual(row[key], new[key])
        self.assertFalse(row['wrong'])
        self.assertTrue(new['wrong'])
        self.assertAlmostEqual(new['bpc']-row['bpc'], 20/(96*LOG))

    def test_clock_frozen_after_22(self):
        self.x[0, 53, 0] = .5
        self.x[0, 54, 1] = 5
        row = self.checked()[3]
        self.assertEqual(row['kept'], 1)
        self.assertTrue(row['wrong'])

    def test_mixture_ignores_prefix_odds(self):
        self.x[0, 32:, 0] = .5
        old = self.checked()
        self.x[0, 31, 0] = 100
        new = self.checked()
        self.assertEqual(new[0]['bpc'], old[0]['bpc'])
        self.assertEqual(new[4]['bpc'], old[4]['bpc'])
        self.assertLess(new[1]['dual'], old[1]['dual'])

    def test_invalid(self):
        for v in (np.nan, np.inf, -1):
            self.x[0, 0, 1] = v
            with self.assertRaises(ValueError):
                replay(self.x)

    def test_auditor_rejects_tampering(self):
        for key in ('bpc', 'dual', 'kept', 'forecasts', 'wrong'):
            rows = self.checked()
            rows[1][key] = 1
            with self.assertRaises(AssertionError):
                audit_passage(self.x[0], rows)

    def test_gate_checks_each_style(self):
        raw = np.zeros((1012, 128, 2))
        raw[:, 32, 1] = 10
        raw[506:, 33, 0] = 19
        rows = replay(raw)
        result = summarize(rows)['rules']['Agree']
        self.assertTrue(result['work'])
        self.assertLess(result['rare_gap'], .03)
        self.assertGreater(result['play']['gap'], .03)
        self.assertFalse(result['passed'])
        self.assertEqual(result['play']['wrong'], 506)
        self.assertTrue(result['play']['wrong_gap'] > 0)

    def test_attribution(self):
        raw = np.zeros((2, 128, 2))
        raw[:, 32, 1] = 9
        raw[0, 33, 0] = 19
        rows = replay(raw)
        d = describe(rows[1], rows[0])
        self.assertEqual(d['wrong'], 1)
        self.assertAlmostEqual(d['wrong_gap'], (rows[1, 0]['bpc']-rows[0, 0]['bpc'])/2)

    def test_panels(self):
        rows = replay(np.zeros((1012, 128, 2)))
        result = summarize(rows)
        data = dict(cases={'2702': result, '2703': copy.deepcopy(result)})
        html = page(data, np.stack([rows, rows]))
        audit_page(html, data)
        with self.assertRaises(AssertionError):
            audit_page(html.replace('256.00', '255.00', 1), data)


if __name__ == '__main__':
    unittest.main()
