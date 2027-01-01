import unittest
import numpy as np

from .flat import Flat
from .encode import WIDTH, OVERLAP, windows


class TestFlat(unittest.TestCase):
    def test_window_edges(self):
        for length,expected in [(0,1),(479,1),(480,1),(481,2),(928,2),(929,3),(4491,10)]:
            original = list(range(length))
            parts = list(windows(original))
            self.assertEqual(len(parts),expected)
            self.assertLessEqual(max(map(len,parts)),WIDTH)
            recovered = parts[0].copy()
            for row in parts[1:]:
                self.assertEqual(recovered[-OVERLAP:],row[:OVERLAP])
                recovered.extend(row[OVERLAP:])
            self.assertEqual(recovered, original)

    def test_best_chunk_address_cutoff_and_ties(self):
        class Bank:
            vectors = np.eye(4,768,dtype='f4')
            def get(self, rows, query=False):
                return self.vectors[rows]
        model = Flat(Bank())
        self.assertEqual(model.ask([1],4)["ranking"],[])
        for chunks in ([1,2,0],[3,3],[0],[1,0]):
            model.observe(chunks)
        model.flush()
        self.assertEqual(model.ask([0],4),dict(ranking=[1,3,4,2],reads=8,candidates=8))
        self.assertEqual(model.ask([3],1)["ranking"],[2])
        model.observe([2])
        model.flush()
        self.assertEqual(model.ask([2],2)["ranking"],[1,5])
