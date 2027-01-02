import unittest
import numpy as np

from .dual import expected, fuse, path, routes
from .growth import ARMS, Forest, D, SIZES


class Checks(unittest.TestCase):
    def test_fusion(self):
        a = dict(ranking=[8,1,5,10],scores=[.8,.7,.6,.4],leaves=[1,5,8,10],
                 counts=[4],reads=4)
        b = dict(ranking=[9,1,4,5],scores=[.9,.7,.6,.6],leaves=[1,4,5,9],
                 counts=[4],reads=4)
        r = fuse(a,b)
        self.assertEqual(r["ranking"],[9,8,1,4])
        self.assertEqual(r["reads"],8)
        self.assertEqual(len(r["leaves"]),6)

    def test_reads(self):
        for j,n in enumerate(SIZES):
            short,long = expected(n,False),expected(n,True)
            self.assertEqual((sum(long),long[0]),(704+188*j,124))
            self.assertEqual((sum(short),short[0]),(352+94*j,62))

    def test_ties(self):
        v = np.zeros(D,dtype=np.float32)
        v[53] = 1
        trees = {a:Forest(a) for a in ARMS}
        for i in range(1024):
            for t in trees.values():
                t.insert(v)
                if i in (0,10,31,34,102):
                    self.assertEqual(path(t,v)["ranking"],list(range(min(i+1,4))))
        for r in routes(trees,v,0).values():
            self.assertEqual(r["ranking"],[0,1,2,3])
