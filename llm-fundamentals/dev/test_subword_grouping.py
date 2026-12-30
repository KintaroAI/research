import unittest
import numpy as np
import word_hierarchy as h


class Checks(unittest.TestCase):
    def test_controls(self):h.controls()

    def test_named(self):
        pos=np.tile(np.arange(32)//4,2)
        v=np.eye(8)[pos]
        result,_=h.view(v,np.arange(64),np.stack((pos,np.arange(64)%8)))
        self.assertEqual(result['purity'],1)
        self.assertEqual(result['hit'],1)
        self.assertLess(result['q99'],.5)

    def test_unrelated(self):
        n=64
        sim=np.full((n,n),.0)
        sim[:32,32:]=np.roll(np.eye(32),4,1)
        self.assertEqual(h.neighbors(sim)[0,4],1.)

if __name__=='__main__':unittest.main()
