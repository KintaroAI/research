"""F631. Deliberately damage rankings, scores and prefix coverage."""
import unittest
import numpy as np

from .graph_gate import available, check_answer, disjoint, SIZES
from .growth_gate import complete


class GraphScoring(unittest.TestCase):
    def test_address_and_score(self):
        x = np.eye(5,dtype=np.float32)
        good = ([0,1,2,3],[0.,1.,1.,1.],5,10)
        self.assertEqual(check_answer(x,x[0],good),0)
        for wrong in (([0,1,2,5],good[1],5,10),([0,1,2,1],good[1],5,10),
                      (good[0],[0.,.8,1.,1.],5,10),(good[0],good[1],0,10)):
            with self.assertRaises(ValueError):
                check_answer(x,x[0],wrong)

    def test_disjoint(self):
        panel = [dict(article=a) for a in (1,1,3,2)]
        swap = disjoint(panel,dict(enumerate(range(4))))
        self.assertEqual(swap,{0:3,1:2,2:1,3:0})
        panel[3]["article"] = 1
        with self.assertRaises(ValueError):
            disjoint(panel,dict(enumerate(range(4))))

    def test_prefixes(self):
        self.assertEqual(sum(map(available,SIZES)),6296)
        self.assertFalse(complete([1,3,4,2,0],[1,0]))
        self.assertTrue(complete([1,3,4,2,0],[1,3,2,4]))
