"""CPU tests of the F145 fixtures, controls, and verdict boundaries."""
import unittest

import numpy as np
import torch

import rare_cue as r
import rare_cue_verify as v


class TestRareCue(unittest.TestCase):
    def test_fixtures(self):
        for setting in [(False, 1450, 145900), (True, 1453, 145903)]:
            obs, signatures = r.inputs(*setting)
            self.assertEqual(len(obs), 40)
            v.data_check(dict(centered=setting[0], pilot=setting[1], probe=setting[2],
                              inputs=signatures))

    def test_matching(self):
        for held, seed in ((True, r.HELD), (False, r.STARTS[0])):
            a = r.cases('1', seed, False, held=held)
            b = r.cases('decoy', seed, False, held=held)
            np.testing.assert_array_equal(a.y, b.y)
            self.assertTrue(np.all((a.x != b.x).sum(-1) == 1))
            self.assertTrue(np.all(np.diff(np.where(b.x[:, 0] < 56)[1].reshape(-1, 2)//128) == 1))
            self.assertTrue(np.all((a.x != a.x[:, :1]).sum(-1)[:, 1:] == 1))

    def test_damage(self):
        data = r.cases('decoy', r.HELD, False, held=True)
        pred = data.decoy[:, None].repeat(8, 1)
        groups = r.score(pred, data)['groups']
        self.assertEqual(groups, v.totals(data.x, pred, 'decoy'))
        self.assertFalse(r.acquired(groups))
        data.x[0, 0, -2] = 0
        with self.assertRaises(ValueError):
            r.check_inputs(data, 'decoy')

    def test_edges(self):
        for correct, recovered, expected in ((461,404,True),(460,404,False),(461,403,False)):
            groups = [dict(correct=correct, recovered=recovered, count=512, conflicts=448)]*3
            self.assertEqual(r.acquired(groups), expected)
            self.assertEqual(v.passed(groups), expected)

    def test_isolation(self):
        for arm in r.ARMS:
            self.assertEqual(r.work(arm), v.audit_work(arm))
        exact = r.reader('Exact', 1451)
        tree = r.reader('Cross', 1451)
        for a, b in zip(exact.parameters(), tree.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(exact.kind, 'dense')
        self.assertEqual(tree.kind, 'tree')
        with torch.no_grad():
            data = r.cases('1', r.HELD, False, held=True)
            x = torch.tensor(data.x[0, :2], dtype=torch.long)
            for model in (exact, tree):
                actual = model(x, last=True)
                torch.testing.assert_close(actual, model(x)[:, -1])
                self.assertFalse(torch.equal(*actual.unbind()))
            self.assertTrue(torch.equal(*tree(x, last=True, erase=True).unbind()))


if __name__ == '__main__':
    unittest.main()
