import unittest
import numpy as np

import audit425
import indirect_probe as p


class TestIndirect(unittest.TestCase):
    def test_controls(self):
        p.controls()

    def test_panel_and_age(self):
        x = np.arange(8)
        y = x+20
        p.eq(p.mix(x, y, 0), [0, 21, 2, 23, 4, 25, 6, 27])
        p.eq(p.mix(x, y, 1), [20, 1, 22, 3, 24, 5, 26, 7])
        p.eq(p.leaders(np.ones((1, 12))), np.arange(8)[None, :])

    def test_outcomes(self):
        rng = np.random.default_rng(4252)
        loc = np.concatenate([np.arange(262), 1024+np.arange(269)])
        ids = np.arange(2048*64).reshape(2048, 64)
        data = dict(loc=loc, unseen=np.ones((531, 32), bool))
        pair = dict(old=ids.copy(), middle=ids.copy())
        pair['old'][:10, 1] += 3

        def log(shape):
            z = rng.uniform(1, 4, size=(*shape, 32, 2))
            z[..., 1] = 0
            return z

        for name in ['Recent', 'Located', 'Wrong', *p.METHODS]:
            data[name] = log((531,) if name == 'Recent' else (2, 531))
            if name in p.METHODS:
                idx = data[name+'List'] = np.broadcast_to(loc[None, :, None]+np.arange(8),
                                                            (2, 531, 8)).copy()
                if name == 'Saved':
                    idx[0, ::2] += 1
                    idx[1, 1::2] += 1
                values = data[name+'Price'] = log((2, 531, 8))
                data[name+'Choice'] = np.stack([p.best(t, v) for t, v in zip(idx, values)])
        result = p.assess(data, pair, ids)
        self.assertEqual(result['decision'], 'success')
        self.assertEqual(result['views']['SavedOld']['eight'], 0)
        self.assertEqual(result['views']['SavedMiddle']['eight'], 531)
        self.assertTrue(p.opportunity(data)[1])
        audit425.effects(*audit425.count(data, {'Pair': pair}, ids, result), result)
        result['views']['SavedOld']['selected'] = 1
        with self.assertRaises(AssertionError):
            audit425.count(data, {'Pair': pair}, ids, result)

    def test_lexical(self):
        x = np.array([[1, 1], [1, 2], [1, 3], [1, 0]])
        query = np.array([[2, 3, 3], [0, 0, 1]])
        score = p.lexical(x, query, np.array([False, True, True, True]))
        p.eq(score[1], np.zeros(4))
        p.eq(p.leaders(score, 2), [[1, 2], [0, 1]])


if __name__ == '__main__':
    unittest.main()
