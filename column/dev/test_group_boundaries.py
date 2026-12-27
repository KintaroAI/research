import unittest
from boundary_credit import split_score

import group_boundaries as gb


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.pieces = gb.dictionary(dict(u='AAB', v='AB', w='AAA', q='BA'))
        labels = ''.join(map(chr, range(65, 101)))
        self.maps = {s: [labels.index(c) for c in gb.transform(labels, word, ())]
                     for s, word in self.pieces.items()}

    def test_codebook(self):
        self.assertEqual(len(set(self.pieces.values())), 12)
        self.assertEqual(self.pieces['d'], 'AA')
        self.assertEqual(self.maps['d'], list(reversed(range(36))))

    def test_same_length_paths_unchanged(self):
        paths = ['vqvqvv', 'uwuwuu']
        self.assertEqual(gb.histories(paths, self.pieces, 1)['Recut'], paths)

    def test_same_stream_changed_cuts(self):
        paths = ['uvwuqv'] * 32
        new = gb.histories(paths, self.pieces, 0)
        self.assertEqual(new, gb.histories(paths, self.pieces, 0))
        self.assertGreater(len(set(new['Recut'])), 1)
        for path in new['Recut']:
            self.assertCountEqual([len(self.pieces[k]) for k in path], [3, 2, 3, 3, 2, 2])
            self.assertEqual(gb.compile_links(self.maps, path),
                             gb.compile_links(self.maps, paths[0]))

    def test_absolute_offsets(self):
        # An interval of six steps can remain intact but gain a call.
        offsets = [0, 2, 4, 6, 9, 12, 15]
        self.assertEqual(gb.span_alignment(0, 6, offsets), 3)
        self.assertIsNone(gb.span_alignment(3, 6, offsets))
        self.assertEqual(gb.span_alignment(6, 15, offsets), 3)

    def test_recovery_with_uninformative_suffix(self):
        stream = ['vwwwww', 'qwwwww'] * 32
        before = {k:v[:] for k, v in self.maps.items()}
        snap = gb.fit(self.maps, stream, [1, 0] * 32)['64']
        self.assertEqual(snap['windows'], 64 * 21)
        self.assertEqual(snap['winner'], 'v')
        self.assertEqual(snap['score'], 1)
        self.assertEqual(self.maps, before)

    def test_center_once_for_both_parts(self):
        # Both subsets have constant y, so within-subset correlations are undefined.
        a, b = split_score([1, 1, 0, 0], [1, 1, 0, 0], [True, True, False, False])
        self.assertEqual((a, b), (0.5, 0.5))
