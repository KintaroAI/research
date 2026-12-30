import unittest

import numpy as np
import audit422
import openquota_probe as p


class TestOpening(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_balanced(self):
        x = np.random.default_rng(4222).integers(100, size=(96, 1024)).astype('f8')
        x[:, ::2] += 1000
        tags = np.arange(1024) % 2 == 1
        actual = dict(p.select(x, tags))
        for key, ref in audit422.select(x, ~tags):
            p.eq(actual[key], ref)
        for n in p.BUDGETS:
            self.assertFalse(tags[actual['Raw'+str(n)]].any())
            self.assertTrue((tags[actual['Balanced'+str(n)]].sum(1) == n//2).all())

    def test_offsets(self):
        ids = np.arange(1024*64).reshape(1024, 64).astype('<u2')
        source = np.stack([row[j % 49:j % 49+16] for j, row in enumerate(ids)])
        hits = p.literal(ids, source)
        p.eq(hits, np.eye(1024, dtype=bool))
        p.eq(hits, audit422.exact(ids, source))

    def test_dates(self):
        data = np.broadcast_to(np.arange(2)[:, None, None], (2, 2048, 4))
        original, middle = p.slice_dates({'A': data}, 'A')
        self.assertTrue((original[::2] == 0).all())
        self.assertTrue((middle[1::2] == 0).all())
        p.eq(original, 1-middle)


if __name__ == '__main__':
    unittest.main()
