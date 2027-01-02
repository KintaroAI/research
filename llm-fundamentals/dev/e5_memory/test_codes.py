import unittest
import numpy as np
from .codes_data import damaged, rank, rerank
from .codes_gate import toy


class Storage(unittest.TestCase):
    def test_tiny(self):
        self.assertEqual(toy(),(3,8))

    def test_ties(self):
        rng = np.random.default_rng(634)
        order = rng.permutation(1024)
        x = np.ones((1024,12),np.float32)
        archives = [(order,np.arange(2))]
        top,ties = rank(x,x[:2],archives)
        self.assertTrue(ties.all())
        self.assertEqual(top[0].tolist(),order[:16].tolist())
        fine = rerank(x,x[:2],top[:,::-1],archives)
        self.assertEqual(fine[0].tolist(),order[:4].tolist())

    def test_disjoint(self):
        with self.assertRaises(ValueError):
            damaged(np.arange(6),np.ones(6))
        q = np.arange(6)
        article = np.array([1,2,3,1,1,3])
        self.assertTrue(np.all(article[damaged(q,article)]!=article))
