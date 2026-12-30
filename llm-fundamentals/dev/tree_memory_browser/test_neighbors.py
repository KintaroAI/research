import unittest
import numpy as np
import neighbors as n
import site_core as core

class NeighborTests(unittest.TestCase):
    def test_ties(self):
        rank,score,extra=n.top(np.array([.3,.9,.3,.3]),np.arange(4)%2==0,np.arange(4),2)
        self.assertEqual(rank,[1,0])
        self.assertEqual(extra,2)
        self.assertAlmostEqual(score,1/3)
    def test_exclusion(self):
        row=np.array([4,5,6,8])
        self.assertEqual(n.top(row,row>4,np.arange(3),2),([2,1],1.,0))
    def test_escaping(self):
        self.assertNotIn('<',core.encode(['</script>']))
    def test_bad_vectors(self):
        self.assertRaises(ValueError,n.unit,np.zeros((32,2)))

if __name__=='__main__':unittest.main()
