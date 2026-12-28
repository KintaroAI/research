"""Tests for the independent F118 audit, including corrupt records."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import verify_frozen_alarms as audit


class Checks(unittest.TestCase):
    def test_phase_edges(self):
        flags = np.zeros(32768, dtype=bool)
        for t in (277, 340, 341, 16660, 16661):
            flags[t-1] = True
        result = audit.episode(flags, 276)
        self.assertEqual(result['windows'], [0, 2, 2, 1])
        self.assertEqual(result['runs'], [0, 2, 1, 0])
        self.assertEqual(result['status'], 'timely')
        self.assertEqual(audit.episode(flags, 0)['runs'], [3, 0, 0, 0])
        self.assertTrue(audit.episode(~np.ones_like(flags), 0)['passed'])
        self.assertFalse(audit.episode(~np.ones_like(flags), 276)['passed'])

    def test_thresholds(self):
        rng = np.random.default_rng(19)
        ids, bpc = rng.integers(4, size=550), rng.uniform(size=550)
        ids[320:345] = 0
        bpc[380:440] += .6
        flags, top, margin = audit.alarms(ids, bpc)
        for t in range(289, 551):
            i = t-289
            old, new = bpc[t-288:t-32], bpc[t-32:t]
            prior, last = list(ids[t-288:t-32]), list(ids[t-32:t])
            m = max([last.count(c) for c in range(4) if prior.count(c) < 64]+[0])
            difference = sum(new)/32-sum(old)/256
            test = difference-5*np.std(old, ddof=1)*np.sqrt(1/32+1/256)
            self.assertAlmostEqual(margin[i], test)
            self.assertEqual(top[i], m)
            self.assertEqual(flags[:, i].tolist(), [m>=24, test>0, test>0 or m>=24])

    def test_tampered(self):
        rng = np.random.default_rng(99)
        prefix = rng.uniform(size=(33056, 4))
        mask = np.ones(prefix.shape, dtype=bool)
        flags = audit.alarms(*audit.select(prefix, mask))[0]
        packed = np.packbits(flags, 1)
        packed[1, -1] ^= 1
        with self.assertRaises(AssertionError):
            audit.audit_case(prefix, mask, [0]*3, 0, packed)
        with self.assertRaises(AssertionError):
            audit.same({'bpc': 1.01}, {'bpc': 1.02})
        with self.assertRaises(AssertionError):
            audit.same({'gate': True}, {'gate': 1})

    def test_precision_and_decision_changes(self):
        prefix = np.tile([1., 2., 3., 4.], (328, 1))
        mask = np.ones(prefix.shape, bool)
        different = prefix.copy()
        different[2, 2] += .0003
        audit.check_precision(prefix, mask, prefix, prefix, different)
        with self.assertRaises(AssertionError):
            audit.check_precision(prefix, mask, different, prefix, prefix)
        with self.assertRaises(AssertionError):
            audit.check_precision(prefix, mask, prefix, different, prefix)
        different[2, 0] += .0003
        with self.assertRaises(AssertionError):
            audit.check_precision(prefix, mask, prefix, prefix, different)
        flat = np.zeros((3,5), dtype=np.uint8)
        audit.check_alarms(prefix, prefix, mask, flat)
        different = prefix.copy()
        different[-10:, 0] += .000001
        with self.assertRaises(AssertionError):
            audit.check_alarms(prefix, different, mask, flat)

    def test_compare_detects_dtype(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/name for name in ('a', 'b')]
            for folder in dirs:
                folder.mkdir()
                for filename in ('SG', 'GS', 'crossings'):
                    np.savez(folder/(filename+'.npz'), data=np.array([10], np.int32))
                for name in ('summary.json', 'comparison.html'):
                    (folder/name).write_text('example')
            np.savez(dirs[1]/'SG.npz', data=np.array([10], np.uint32))
            with self.assertRaises(AssertionError):
                audit.compare(*dirs)


if __name__ == '__main__':
    unittest.main()
