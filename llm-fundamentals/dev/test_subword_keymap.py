"""F409. Test the maps, calibration split and decisions on synthetic keys only."""
import unittest

import numpy as np

import audit409
import keymap_probe as p


class Checks(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_maps(self):
        rng = np.random.default_rng(28)
        x = rng.normal(size=(400, 24)).astype('f2')
        y = rng.normal(size=(400, 24)).astype('f2')
        for k in p.MAPS:
            m = p.solve(k, x, y)
            audit409.equations(k, m, x, y)
            m[0, 0] += .5
            with self.assertRaises(AssertionError):
                audit409.equations(k, m, x, y)

    def test_identity(self):
        r = np.random.default_rng(937)
        x = r.normal(size=(2048, 16))
        y = x+42
        for k in ['Shift', 'Orthogonal']:
            np.testing.assert_allclose(p.apply(x, p.solve(k, x, y)), y, atol=1.e-11, rtol=0)
        with self.assertRaises(AssertionError):
            p.solve('Ridge', x*0, y)

    def test_membership(self):
        ids = np.arange(128, dtype='u2').reshape(2, 64)
        anchors = np.stack((ids[0, 32:48], ids[1, :16], ids[0, 32:48]))
        mask = p.absent(ids, anchors)
        p.eq(mask, [[1, 1, 0, 1], [0, 1, 1, 1]])

    def test_summary(self):
        rng = np.random.default_rng(409)
        ids = np.arange(2048*64).reshape(2048, 64)
        left = rng.random((2048, 4)) > .05
        raw = {}
        for k in ['Practice', 'Split']:
            q = rng.normal(size=(8192, 128)).astype('f2')
            wrong = ids.copy()
            wrong[:256] += 1
            raw[k] = dict(old=wrong, new=ids, query=q, refresh=q)
        matrix = np.vstack((np.eye(128), np.arange(128)))
        maps = {k: matrix for k in p.MAPS}
        ranks = {}
        for k in (*p.REFERENCES, *p.MAPS):
            rate = dict(Ridge=.35, Initial=.40, Saved=.10, Wrong=.12,
                        Reverse=.30, ReverseWrong=.05).get(k, .2)
            wins = rng.random((2048, 4)) < rate
            indices = np.arange(2048)[:, None, None]+np.arange(10)
            ranks[k] = (indices+(~wins)[:, :, None]) % 1024
            ranks[k+'Ties'] = np.zeros(8192, bool)
        result = p.assess(raw, maps, ranks, ids, left)
        self.assertEqual(result['decision'], 'success')
        self.assertEqual(result['secondary'], 'negative')
        audit409.recount(result, raw, ranks, maps, ids, left, check=False)


if __name__ == '__main__':
    unittest.main()
