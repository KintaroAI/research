import unittest
import torch
from .lexical_gate import fixture, rotate, nearest, select, POSITIONS


class TestVocabulary(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(fixture(),1)
        tables = {k:(torch.eye(2),torch.tensor([11,14])) for k in POSITIONS}
        tables[-1] = torch.eye(2),torch.tensor([11,12])
        slots = torch.eye(2)[:,None,:].expand(-1,5,-1)
        ids = select(slots,tables)
        self.assertEqual(ids[0].tolist(),[11,11,279,11,3745,11,11,624])
        self.assertEqual(select(slots,tables,True)[1,0].item(),12)
        self.assertEqual(rotate(ids,tables)[1].tolist(),[11,14,279,14,3745,14,11,624])

    def test_invalid(self):
        for x in (torch.zeros(1,2),torch.full((1,2),torch.nan)):
            with self.assertRaises(ValueError):
                nearest(x,torch.eye(2),torch.tensor([1,2]))
