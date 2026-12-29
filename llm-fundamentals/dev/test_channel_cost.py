import copy
import unittest

import torch

import channel_cost as cost
from channel_model import Reader
from story_normalized import Reader as Baseline


class CostTests(unittest.TestCase):
    def test_dense(self):
        x = torch.arange(32)[None]
        torch.manual_seed(1461)
        a = Baseline('Dense')
        torch.manual_seed(1461)
        b = Reader('Dense', 256)
        self.assertTrue(torch.equal(cost.flat(a), cost.flat(b)))
        self.assertTrue(torch.equal(a(x), b(x)))

    def test_order(self):
        self.assertEqual(64, len(set(cost.jobs())))
        for i in range(4):
            self.assertEqual(set(cost.ARMS), {arm for _, _, arm in list(cost.jobs())[i::16]})

    def test_reject_parity_damage(self):
        _, rates = cost.inputs(cost.SHAPE, 0, True)
        row = dict(steps=[dict(rate=r, graph=[2., 1.], eager=[2., 1.], correct=True,
                               counts=True, first_rate=i == 0, first_batch=i == 0)
                          for i, r in enumerate(rates.tolist())],
                   layers=[dict(mismatch=0, values=0, bound=8.) for _ in range(4)],
                   suffix=[0, 0, 0], eager_shift=1., graph_shift=1., delta=.001, still=True)
        self.assertTrue(cost.parity_ok(row, rates))
        for key, value in [('delta', .021), ('still', False), ('eager_shift', 0.)]:
            self.assertFalse(cost.parity_ok(dict(row, **{key: value}), rates))
        for key, value in [('correct', False), ('counts', False), ('graph', [2.02, 1.])]:
            bad = copy.deepcopy(row)
            bad['steps'][-1][key] = value
            self.assertFalse(cost.parity_ok(bad, rates))


if __name__ == '__main__':
    unittest.main()
