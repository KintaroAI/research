"""F118. Synthetic checks including clocks, edge slicing and blind alarms."""
import unittest

import numpy as np

from shift_text import held_indices, reverse_words
import frozen_alarms as alarms


class Words(unittest.TestCase):
    def test_held_pairs(self):
        keep = [i for i in range(512) if i not in (61,164,214,238,344,374)]
        np.testing.assert_array_equal(held_indices(), keep)

    def test_cut_after_render(self):
        x = b'one extremely long story'
        self.assertEqual(reverse_words(x), b'eno ylemertxe gnol yrots')
        self.assertNotEqual(reverse_words(x)[5:17], reverse_words(x[5:17]))
        self.assertEqual(reverse_words(reverse_words(x)), x)
        self.assertEqual(reverse_words(b'  ab cd e '), b'  ba dc e ')



class AlarmTests(unittest.TestCase):
    def test_invitation_and_ties(self):
        loss = np.array([[5., 4., 1., 1.], [1., 4., 3., 2.]])
        mask = np.array([[1, 1, 1, 1], [0, 0, 1, 1]], dtype=bool)
        ids, bpc = alarms.choose(loss, mask)
        np.testing.assert_array_equal(ids, [2, 3])
        np.testing.assert_allclose(bpc*32*np.log(2), [1, 2])
        with self.assertRaises(AssertionError):
            alarms.choose(loss, mask & False)

    def test_winner_boundary_and_history(self):
        for before, recent, hit in ((63,24,True), (64,24,False), (0,23,False)):
            ids = np.ones(289, dtype=int)
            ids[1:1+before] = 0
            ids[-recent:] = 0
            flags, _, _ = alarms.signals(ids, np.ones(len(ids)))
            self.assertEqual(flags[:, 0].tolist(), [hit, False, hit])

    def test_sample_deviation_and_strict_test(self):
        ids = np.zeros(289, dtype=int)
        bpc = np.r_[400., np.tile([1., 3.], 128), np.full(32, 2.)]
        scale = 5*np.sqrt(1/32+1/256)
        for sd, hit in [(1., False), (np.sqrt(256/255)+1e-7, True)]:
            bpc[-32:] = 2 + scale*sd
            flags, _, _ = alarms.signals(ids, bpc)
            self.assertEqual(flags[:, 0].tolist(), [False, hit, hit])
        self.assertFalse(alarms.signals(ids, np.full(289, 2.))[0].any())

    def test_no_lookahead(self):
        rng = np.random.default_rng(992)
        ids = rng.integers(4, size=580)
        loss = rng.random(len(ids))
        ids[310:400] = 3
        loss[410:440] += 2.
        full = alarms.signals(ids, loss)
        for stop in range(1, len(ids)-287):
            short = alarms.signals(ids[:288+stop], loss[:288+stop])
            for a, b in zip(full, short):
                np.testing.assert_array_equal(a[..., :stop], b)

    def test_no_retry_and_no_reset(self):
        offset = 276
        hits = np.zeros(32768, dtype=bool)
        hits[offset-1:offset+3] = True
        hits[offset+63:offset+65] = True
        hits[offset+16384] = True
        s = alarms.describe(hits, offset)
        self.assertEqual((s['alarm'], s['status'], s['passed']), (offset, 'early', False))
        self.assertEqual(s['windows'], [1, 4, 1, 1])
        self.assertEqual(s['runs'], [1, 1, 0, 1])
        hits[:offset+63] = False
        self.assertTrue(alarms.describe(hits, offset)['passed'])
        hits[offset+63] = False
        self.assertEqual(alarms.describe(hits, offset)['status'], 'late')
        hits[offset+64] = False
        self.assertEqual(alarms.describe(hits, offset)['status'], 'return')
        self.assertFalse(alarms.describe(hits, 0)['passed'])
        self.assertTrue(alarms.describe(hits & False, 0)['passed'])

    def test_entire_overlay(self):
        base = np.zeros((288+32768, 4), dtype=np.int16)
        changed = base + 17
        for offset in (0, *alarms.OFFSETS):
            x = alarms.overlay(base, changed, offset)
            self.assertFalse(x[:288+offset].any())
            self.assertFalse(x[288+offset+16384:].any())
            self.assertEqual(np.count_nonzero(x), 4*16384 if offset else 0)
            self.assertFalse(base.any())


if __name__ == '__main__':
    unittest.main()
