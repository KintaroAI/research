"""F406. Independent ranking and reporting fixtures without any experimental packets."""
import unittest

import numpy as np

import audit406
import keydrift_probe as p


class Checks(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_rankings(self):
        rng = np.random.default_rng(416)
        q = rng.normal(size=(8192, 128)).astype('f2')
        x = p.average(q)
        p.eq(x, audit406.pool(q))
        heads, ties = p.search(q, x)
        audit406.verify_order(q, x, heads, ties.reshape(2048, 4))
        heads[0, 0, 0] = heads[0, 0, 1]
        with self.assertRaises(AssertionError):
            audit406.verify_order(q, x, heads, ties.reshape(2048, 4))

    def test_ambiguity(self):
        ids = np.arange(2048*64).reshape(2048, 64)
        ids[80, 16:] = ids[0, :48]
        ids[100, 5:21] = ids[0, 48:]
        ids[1200] = ids[0]
        ids[1500, 16:32] = ids[1500, :16]
        valid = p.unambiguous(ids)
        p.eq(valid, audit406.single_owner(ids))
        self.assertFalse(valid[0].any())
        self.assertTrue(valid[1200:].all())

    def test_decisions(self):
        a = p.decision(.19, .24, [.01, .05], [.00, .04], -.05, [0, 0], [-.01, -.01])
        self.assertEqual(a, ('inconclusive', 'inconclusive'))
        b = p.decision(.47, .31, [.01, -.16], [.00, -.19], .16, [-.01, .02], [-.015, .015])
        self.assertEqual(b, ('negative', 'success'))
        c = p.decision(.30, .28, [0, -.02], [-.01, -.03], .02, [-.02, -.02], [-.021, -.03])
        self.assertEqual(c, ('success', 'inconclusive'))

    def test_reporting(self):
        rng = np.random.default_rng(65)
        ids = np.arange(2048*64).reshape(2048, 64)
        bad = ids.copy()
        bad[::2, 0] += 1
        q = rng.normal(size=(8192, 128)).astype('f2')
        raw = {k: dict(query=q, tree=q, head=q, old=bad, new=ids, refresh=q) for k in ['Split', *p.ARMS]}
        ranks = {}
        for k, _, _, _ in p.cases(raw):
            row = np.arange(2048)[:, None, None]+np.arange(10)
            shift = rng.integers(0, 2, (2048, 4, 1))
            if k == 'PracticeSaved':
                shift[:] = 1
            ranks[k] = (row+shift) % 1024
            ranks[k+'Ties'] = np.zeros((2048, 4), bool)
        summary = p.assess(raw, ranks, ids)
        self.assertFalse(p.gate(summary))
        self.assertEqual(summary['prior'], 4096)
        self.assertEqual(summary['decision'], 'negative')
        self.assertEqual(summary['views']['PracticeSaved']['joint'], 0)
        self.assertEqual(summary['views']['PracticeFresh']['count'], summary['views']['PracticeFresh']['joint'])
        audit406.recount(summary, raw, ranks, ids, check=False)


if __name__ == '__main__':
    unittest.main()
