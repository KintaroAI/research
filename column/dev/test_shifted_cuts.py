import unittest
from itertools import product

from group_boundaries import dictionary, span_alignment
from shifted_cuts import correlation, cuts, expand, present, shift, vocabulary


class ShiftedCuts(unittest.TestCase):
    def setUp(self):
        self.pieces = vocabulary(dictionary(dict(u='AAB', v='AB', w='AAA', q='BA')))

    def test_complete_inventory(self):
        self.assertEqual(self.pieces['0'], 'AAAA')
        self.assertEqual(self.pieces['s'], 'BBBB')
        self.assertEqual(set(self.pieces.values()),
                         {''.join(w) for n in range(1,5) for w in product('AB', repeat=n)})

    def test_end_lengths(self):
        for path, direction, ends in [('vvvvvv', -1, (1,3)), ('vvvvvv', 1, (3,1)),
                                      ('uuuuuu', -1, (2,4)), ('uuuuuu', 1, (4,2))]:
            result = shift(path, self.pieces, direction)
            self.assertEqual((len(self.pieces[result[0]]), len(self.pieces[result[-1]])), ends)
        with self.assertRaises(ValueError):
            shift('uvuquw', self.pieces, 0)

    def test_every_possible_length_pattern(self):
        for seq in product('uv', repeat=6):
            path = ''.join(seq)
            a = cuts(path, self.pieces)
            for d in (-1, 1):
                new = shift(path, self.pieces, d)
                self.assertEqual(expand(path, self.pieces), expand(new, self.pieces))
                b = cuts(new, self.pieces)
                self.assertEqual(b[1:-1], [k+d for k in a[1:-1]])
                for width in (2,3):
                    for i in range(7-width):
                        self.assertIsNone(span_alignment(a[i], a[i+width], b))

    def test_direction_stream_is_prefix_stable(self):
        paths = ['uvuwqv'] * 16
        long, d = present(paths, self.pieces, 1)
        self.assertEqual(set(d), {-1,1})
        self.assertEqual(present(paths[:5], self.pieces, 1), (long[:5], d[:5]))

    def test_correlation_sign_and_absence(self):
        self.assertEqual(correlation([2, 0, 0], [1, 0, 0]), 1)
        self.assertEqual(correlation([0, 1, 0], [1, 0, 1]), -1)
        self.assertEqual(correlation([0, 0, 0], [1, 0, 1]), 0)
