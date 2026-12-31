"""F500. The first and last line breaks define the book, not arbitrary inner ones."""
import unittest
import numpy as np

from linebreak_panel import separators
from storytime_result import checks, ORDERS
from test_recsa_storytime import thresholds


class Separator(unittest.TestCase):
    def test_inner(self):
        x = np.zeros(1024, dtype=int)
        x[[139, 140, 177, 180, 181, 188, 189, 300, 301, 401, 402]] = 198
        np.testing.assert_array_equal(separators(x, 350), [139, 300])

    def test_missing(self):
        x = np.zeros(1024, dtype=int)
        x[[139, 140, 190, 400, 401]] = 198
        with self.assertRaises(AssertionError):
            separators(x, 350)

    def test_activation(self):
        r = {k: dict(Short=dict(wins=15), Near=dict(wins=32), Blind=dict(wins=0, unchanged=64))
             for k in ORDERS}
        assert not all(checks(r).values())
        r['DenseLong']['Short']['wins'] = 16
        assert all(checks(r).values())
        r['TreeFirstLong']['Near']['wins'] = 15
        assert not all(checks(r).values())

    def test_thresholds(self):
        thresholds()


if __name__ == '__main__':
    unittest.main()
