"""CPU tests on constructed inputs. No model or research corpus required."""
import unittest

import numpy as np
import reindex_panel as panel
import reindex_read as lookup
import reindex_score as score

eq = np.testing.assert_array_equal


class TestArchive(unittest.TestCase):
    def test_dates(self):
        panel.controls()
        rng = np.random.default_rng(71)
        loc = np.r_[rng.permutation(1024)[:768], 1024+rng.permutation(1024)[:768]]
        age = panel.rotations(loc)
        q = np.arange(panel.N)
        for d in range(6):
            eq(age[(d-q) % 6, loc], d)
        loc[0] = loc[1]
        with self.assertRaises(AssertionError):
            panel.rotations(loc)

    def test_postings(self):
        bank = np.zeros((1024, 64), 'u2')
        bank[99] = 1
        bank[[7, 1000]] = 2
        ptr, rows = panel.posting(bank, np.array([False, True, True]))
        eq(ptr, [0, 0, 1, 3])
        eq(rows, [99, 7, 1000])
        score, touched = panel.scan(ptr, rows, np.array([[0, 1, 1, 2], [0, 2, 2, 2]]))
        eq(panel.leaders(score)[:, :3], [[99, 7, 1000], [7, 1000, 0]])
        self.assertEqual(touched, 5)

    def test_disjoint(self):
        q = np.ones((1536, 128))
        keys = np.ones((2048, 128))
        present = panel.learned(q, keys, False)
        missing = panel.learned(q, keys, True)
        eq(present[::768], np.arange(8)+np.array([0, 1024])[:, None])
        eq(missing, present[::-1])

    def test_cache(self):
        loc = np.r_[np.arange(768), 1024+np.arange(768)]
        raw = np.arange(2048, dtype='<u2')[:, None].repeat(64, axis=1)
        a = dict(source=raw, age=panel.rotations(loc))
        places = np.tile(loc, (6, 1))
        for arm in panel.ARMS:
            a[arm+'Read'] = np.tile(raw[None, :], (6, 1, 1))
        a['FirstRead'][0, 0, 3] += 23
        lookup.catalogue(a)
        self.assertEqual(len(a['vocab']), 2049)
        actual = lookup.labels(a, 'First', 'Lexical', places)
        lit = lookup.labels(a, 'First', 'Literal', places)
        self.assertEqual((actual != lit).sum(), 1)
        eq(lookup.labels(a, 'First', 'Current', places), lit)
        eq(lit//65536, np.tile(np.arange(1536), (6, 1)))
        self.assertEqual(a['vocab'][actual[0, 0] % 65536, 3], 23)
        self.assertEqual(a['vocab'][lit[0, 0] % 65536, 3], 0)
        eq(panel.by_date(actual), lookup.direct(a, 'First', loc))

    def test_selection(self):
        slots = np.array([[6, 7, 4, 5, 2, 3, 0, 1]])
        cost = np.zeros((1, 8, 32, 2))
        cost[:, :, :, 0] = np.log(2.)
        cost[:, 2, :2, 0] = 0.
        cost[:, 6, :1, 0] = 0.
        win, gap = lookup.choose(slots, cost)
        eq(win, [4])
        self.assertAlmostEqual(gap[0], 1.)
        cost[:, 6, :2, 0] = 0.
        win, gap = lookup.choose(slots, cost)
        eq(win, [4])
        eq(gap, 0.)
        cuts = dict(Lexical=3., Learned=2.)
        for idx in panel.INDEX:
            self.assertEqual(lookup.cutoffs(cuts, idx), 3. if idx in ('Lexical', 'Literal') else 2.)

    def test_decisions(self):
        score.controls()


if __name__ == '__main__':
    unittest.main()
