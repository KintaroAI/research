import unittest
import numpy as np

import audit417
import vintage_probe as p


def fixture():
    rng = np.random.default_rng(4172)
    ids = np.arange(2048*64).reshape(2048, 64)
    raw = {}
    for key in ('Split', 'Practice', *p.MODELS):
        q = rng.normal(size=(8192, 128)).astype('f2')
        a = raw[key] = dict(query=q, new=ids.copy())
        for field in ('Old', 'Middle'):
            x = a[field.lower()] = ids.copy()
            x[rng.integers(0, 2048, size=90), 1] += 1
            a['refresh'+field] = q
    return ids, raw


class Check(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_keys(self):
        ids, raw = fixture()
        keys = {n: k for n, _, k in p.indices(raw)}
        for i in (0, 1):
            a = keys['PairSavedMix'+str(i)]
            np.testing.assert_array_equal(a[i::2], keys['Initial'][i::2])
            np.testing.assert_array_equal(a[1-i::2], keys['PracticeFresh'][1-i::2])

    def test_mixed(self):
        ids, raw = fixture()
        rng = np.random.default_rng(4173)
        ranks = {}
        target = np.arange(2048)[:, None, None]+np.arange(10)
        for name, _, _ in p.indices(raw):
            shift = rng.integers(0, 2, (2048, 4, 1))
            if name in ('PairSavedMix0', 'PairSavedMix1'):
                parity = int(name[-1])
                shift[parity::2] = 0
                shift[1-parity::2] = 1
            ranks[name] = (target+shift) % 1024
            ranks[name+'Ties'] = np.zeros((2048, 4), bool)
        report = p.assess(raw, ranks, ids)
        for age, expected in [('Old', 8192), ('Middle', 0)]:
            v = report['views']['PairSavedMix'+age]
            self.assertEqual(v['middleWins'], 0)
            self.assertEqual(v['top'], expected)
        self.assertLess(report['views']['PairSavedMixOld']['joint'], 8192)
        audit417.recount(report, raw, ranks, ids, verify=False)
        report['views']['PairSavedMixOld']['joint'] = 8192
        with self.assertRaises(AssertionError):
            audit417.recount(report, raw, ranks, ids, verify=False)

    def test_two_dates(self):
        self.assertEqual(p.verdict(['success', 'negative']), 'negative')
        self.assertEqual(p.verdict(['inconclusive', 'success']), 'inconclusive')
        with self.assertRaises(AssertionError):
            p.verdict(['success'])


if __name__ == '__main__':
    unittest.main()
