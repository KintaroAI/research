"""F476. Constructed eligibility, assignment, risk and rank controls."""
import unittest
import numpy as np

import tagtest_data as data
import tagtest_score as calc


class TestConfirmation(unittest.TestCase):
    def test_filters(self):
        original = np.arange(128, dtype='u2')
        other = original+500
        bad = other.copy()
        bad[64:80] = original[:16]
        leak = other.copy()
        leak[:16] = original[64:80]
        distract = other[:64]+1000
        rows = [(i, 128, 0, x) for i, x in enumerate([original, original, bad, leak, other])]
        short = [(i, 64, 0, x) for i, x in enumerate([original[:64], distract])]
        chosen, skipped = data.reserve(rows, short, 2, 1)
        self.assertEqual(skipped, [3, 1])
        self.assertEqual(len(chosen), 3)
        with self.assertRaises(AssertionError):
            data.reserve(rows, short, 3, 1)

    def test_date(self):
        candidates = [(i, 128, 0, np.full(128, i, 'u2')) for i in range(4096)]
        a = data.arrange(candidates)
        data.eq(a['source'][a['loc'], 0], np.arange(3072))
        data.eq(a['age'][a['loc']], np.arange(3072) % 6)
        for j in range(4):
            counts = np.bincount(a['age'][j*1024:j*1024+1024])
            data.eq(counts, [171, 171, 171, 171, 170, 170])

    def test_boundaries(self):
        row = dict(full=900, eligible=700, dates=[112]*6, offered=333, displaced=33,
                   recent=2.5, direct=2.3, wrong=2.6)
        self.assertEqual(calc.gates([row]), (0, 0, 0))
        for entry, fail in [('full', 860), ('eligible', 610), ('dates', [100]*6)]:
            self.assertEqual(calc.gates([{**row, entry: fail}]), (1, 0, 0))
        self.assertEqual(calc.gates([{**row, 'displaced': 39}]), (0, 1, 0))
        self.assertEqual(calc.gates([{**row, 'wrong': 2.4}]), (0, 0, 1))

    def test_ties_and_splits(self):
        a = dict(Rare8Tags=np.full((4096, 8), 65535, 'u2'), df=np.zeros(10000, 'u4'),
                 letters=np.ones(10000, bool), text=np.full((3072, 128), 7, 'u2'))
        a['Rare8Tags'][[1, 1234, 2222, 3300], 0] = 7
        calc.rank(a, 'Rare8', 'Present')
        calc.rank(a, 'Rare8', 'Missing')
        data.eq(a['PresentRare8List'][::768, 0], [1, 1234, 2222, 3300])
        data.eq(a['MissingRare8List'][::768, 0], [1234, 1, 3300, 2222])
        data.eq(a['PresentRare8List'][0], [1, 0, 2, 3, 4, 5, 6, 7])

    def test_controls(self):
        calc.controls()


if __name__ == '__main__':
    unittest.main()
