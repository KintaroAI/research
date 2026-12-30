"""F369. Test exact path enumeration and the cost contributions."""
import unittest
import numpy as np
import chronology_probe as work


class Check(unittest.TestCase):
    def test_paths(self):
        work.controls()

    def test_pricing(self):
        x=np.zeros((2,24,64))
        x[:,:,16]=4
        x[:,:,24]=8
        x[:,:,52]=100
        p=work.prices(x)
        for k,n in dict(Full=112,Inside=108,Boundary=4,Pairs=36,PairsInside=24).items():
            np.testing.assert_array_equal(p[k],n)
        x[1,0,22]=1
        with self.assertRaises(AssertionError):
            work.prices(x)

    def test_causal_pairs(self):
        # Price each next item by the sum of all its predecessors.
        v=np.cumsum(work.PATHS+1,axis=1)
        x=np.repeat(v[None,:,:],16,axis=2)
        scores=work.prices(x)
        np.testing.assert_array_equal(scores['Pairs'][0],16*(20-work.PATHS[:,-1]-1))
        self.assertFalse((scores['Pairs']==scores['Full']).any())


if __name__=='__main__':unittest.main()
