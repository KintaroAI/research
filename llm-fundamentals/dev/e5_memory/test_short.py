import unittest

from .short_encode import split


class ShortTest(unittest.TestCase):
    def test_boundaries(self):
        for n, length in [(0,1), (120,1), (121,2), (232,2), (233,3), (456,4), (457,5), (4491,41)]:
            x = list(range(n))
            chunks = split(x)
            self.assertEqual(len(chunks), length)
            for i, row in enumerate(chunks):
                self.assertEqual(row, x[i*112:i*112+120])
