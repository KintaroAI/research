"""F471. CPU fixtures exercise static and migrated tags without reading any corpus."""
import unittest

import numpy as np

import tag_index as tags
import tag_scores as scores

eq = np.testing.assert_array_equal


class TestSparseAddresses(unittest.TestCase):
    def test_controls(self):
        tags.controls()

    def test_frequency(self):
        x = np.random.default_rng(53).integers(0, 24, (513, 64), dtype='u2')
        counts = tags.frequency(x)
        eq(counts, tags.count_again(x))
        eq(counts[:24], [sum(t in v for v in x) for t in range(24)])
        self.assertEqual(counts.nbytes, 40000)
        self.assertEqual(tags.weights(counts)[9999], np.log(65537))

    def test_tie(self):
        x = np.tile(np.arange(100, 36, -1, dtype='u2'), (2, 1))
        ok = np.arange(tags.VOCAB) >= 36
        df = np.zeros(tags.VOCAB, 'u4')
        a = tags.addresses(x, ok, df, True)
        b = tags.addresses(x, ok, df, False)
        eq(a['Rare16'], b['Read16'])
        eq(a['Rare16'][0], np.arange(37, 53))
        eq(a['First16'][0], x[0, :16])

    def test_banks(self):
        x = np.full((2048, 8), tags.PAD, 'u2')
        x[[1, 5, 1234], 0] = 2
        x[[1, 999], 1] = 3
        x[[5, 1234], 1] = 10
        freq = np.zeros(tags.VOCAB, 'u4')
        freq[3] = 65535
        q = np.full((1536, 32), 3, 'u2')
        q[:, :2] = [2, 10]
        letters = np.arange(tags.VOCAB) > 1
        found = tags.rank(x, q, letters, freq, False)
        absent = tags.rank(x, q, letters, freq, True)
        eq(found[0, :4], [5, 1, 999, 0])
        eq(found[-1, :2], [1234, 1024])
        eq(found[::-1], absent)
        x[1, 2] = 2
        with self.assertRaises(AssertionError):
            tags.rank(x, q, letters, freq, False)

    def test_migration(self):
        source = np.tile(np.arange(64, dtype='u2'), (2, 1))
        old = np.tile(source[None], (6, 1, 1))
        damaged = old.copy()
        damaged[1, 0, 2] = 81
        a = dict(BookendsRead=old, LatestRead=damaged, source=source, letters=np.ones(tags.VOCAB, bool),
                 df=tags.frequency(source))
        count = tags.construct(a)
        self.assertEqual(count['Latest'], [2, 1, 2, 2, 2, 2])
        eq(a['LatestRead16Tags'][1, 0, 0], 81)
        eq(a['BookendsRead16Tags'][1], a['Rare16Tags'])
        eq(old[1, 0, 2], 2)

    def test_decisions(self):
        scores.controls()


if __name__ == '__main__':
    unittest.main()
