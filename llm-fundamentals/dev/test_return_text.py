"""F139 data tests independent of the corpus archives."""
import unittest

import numpy as np

import return_text as rt


class ReturnText(unittest.TestCase):
    def test_one_excerpt_per_long_gpt35_story(self):
        records = [dict(source='GPT-4', story='a'*129),
                   dict(source='GPT-3.5', story='b'*128),
                   dict(source='GPT-3.5', story='C'*64+'!? 42 '+'D'*64),
                   dict(source='GPT-3.5', story='ef'*200)]
        first, second = list(rt.excerpts(16, records, np.random.default_rng(10)))
        self.assertEqual(first, ((16, 2, 0), b'c'*64+b' '+b'd'*64))
        self.assertEqual(second[0][:2], (16, 3))
        self.assertEqual(len(second[1]), 129)
        self.assertEqual(second[1], (b'ef'*200)[second[0][2]:][:129])

    def test_all_offsets_and_both_corpora(self):
        seen = set()
        rt.reserve(seen, np.array([np.arange(129)], np.uint8))
        self.assertEqual(len(seen), 82)
        # The last old span occurs first in a candidate. A 47-byte match is legal.
        bad = bytes(range(81, 129)) + b'a'*81
        ok = bytes(range(82, 129)) + b'b'*82
        rows, indices, rejected = rt.take([(5, bad), (6, ok)], seen, 1)
        self.assertEqual((rows.tobytes(), indices.tolist(), rejected), (ok, [6], 1))
        # Disallow a match with the accepted passage in the second draw as well.
        with self.assertRaises(ValueError):
            rt.take([(8, b'x'*81 + ok[:48])], seen, 1)

    def test_blinded_pair(self):
        ordinary = np.zeros((96, 320, 129), np.uint8)
        returns = np.broadcast_to(np.arange(1, 9, dtype=np.uint8)[None, :, None], (96, 8, 129))
        data, flags = rt.paired(ordinary, returns)
        self.assertEqual(set(data), {'A', 'B'})
        self.assertFalse(ordinary.any())
        self.assertEqual(set(flags['play_A']), {False, True})
        self.assertFalse(flags['changed'][:, :64].any())
        np.testing.assert_array_equal(flags['changed'][:, 64:].reshape(96, 8, 32).sum(axis=2), 1)
        for e in range(96):
            plain, sparse = ('B', 'A') if flags['play_A'][e] else ('A', 'B')
            self.assertFalse(data[plain][e].any())
            self.assertFalse(data[sparse][e, ~flags['changed'][e]].any())
            np.testing.assert_array_equal(data[sparse][e, flags['changed'][e]], returns[e])
            rng = np.random.Generator(np.random.PCG64(1392800+e))
            expected = [j + int(rng.integers(32)) for j in range(64, 320, 32)]
            np.testing.assert_array_equal(np.flatnonzero(flags['changed'][e]), expected)
            self.assertEqual(bool(flags['play_A'][e]), bool(rng.integers(2)))
