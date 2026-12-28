from unittest import TestCase
import torch
from torch.nn.functional import one_hot
from prototype_swaps import assignments, measure, read, verdict


class Swaps(TestCase):
    def test_partition(self):
        keys = ['16-16', '16-64', '64-16', '64-64']
        choices = [[0,0,0,0,1], [1,0,1,0,0], [0,1,1,0,1], [1,1,1,1,0]]
        forecasts = {k: one_hot(torch.tensor(c), 2).double() for k, c in zip(keys, choices)}
        result = measure(forecasts, torch.zeros(5, dtype=torch.long), torch.tensor([1,0,0,0,1]).bool())
        self.assertEqual(result['breakdown'], dict(votes=1, locations=1, either=1, together=1))
        self.assertEqual(result['retained'], dict(votes=1, locations=0))
        self.assertEqual(result['same_ids'], 1)
        self.assertEqual(result['scores']['64-64']['brier'], 1.6)
        self.assertEqual(verdict([result])['decision'], 'inconclusive')

    def test_read(self):
        cells = [dict(prototypes=[[1.,0.],[0.,1.]], counts=[[3,1],[2,8]])]
        ids = assignments(torch.tensor([[1.,1.],[0.,1.]]), cells)
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(read(ids, cells).tolist(), [[.75,.25],[.2,.8]])

    def test_tie(self):
        p = {k: torch.full((1, 2), .5) for k in ('16-16','16-64','64-16','64-64')}
        result = measure(p, torch.tensor([0]), torch.tensor([True]))
        self.assertEqual(result['scores']['16-16']['ties'], 1)
        self.assertEqual(result['scores']['16-16']['correct'], 1)
        self.assertEqual(verdict([result])['decision'], 'inconclusive')

    def test_margin(self):
        for v, p, e, b, expected in ((2,1,0,1,'inconclusive'), (2,1,1,0,'votes'), (1,2,0,0,'locations')):
            r = dict(breakdown=dict(votes=v, locations=p, either=e, together=b))
            self.assertEqual(verdict([r])['decision'], expected)
