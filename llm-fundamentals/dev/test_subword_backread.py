"""F322. CPU checks of paired changes, gates, byte retention and group alignment."""
import unittest
from unittest.mock import patch

import numpy as np

import audit322
import subword_backread as run


class Frozen(unittest.TestCase):
    def test_groups(self):
        x = np.arange(32).reshape(4,8)
        prior,y = x.copy(),x.copy()
        prior[0,3] = 99
        y[1,4:] = 51
        y[3,0] = -1
        seen = np.array([False,False,True,True])
        args = x,seen,prior,y,np.roll(y,2,0)
        r,h = run.tally(*args)
        self.assertEqual(r['absent'],dict(n=2,tokens=12,exact=1,agreement=11,donor=0,fixed=1,damaged=1))
        np.testing.assert_array_equal(h,[True,False])
        self.assertEqual(r,audit322.score(x,prior,y,args[-1],seen)[0])

    def test_erase(self):
        retained = []
        def record(model,arr,table):
            retained.append(arr)
            return np.zeros((2,1024),np.uint8)
        with patch.object(run.leaf,'send',record):
            ids = np.ones((2,8),int)
            self.assertEqual(run.send(None,ids).nbytes,2048)
            self.assertEqual(ids.sum(),16)
            self.assertFalse(retained[0].any())

    def test_qualify(self):
        run.boundaries()

    def test_paired(self):
        z = np.arange(83)
        hits = dict(Old=z%2==1,Eight=z%5==1,Dual=z>33)
        result,expected = run.contrasts(hits),audit322.paired(hits)
        for k in expected:
            np.testing.assert_allclose(result[k]['ci95'],expected[k]['ci95'],atol=1e-12)
        self.assertGreater(result['Eight']['estimate'],result['Old']['estimate'])

    def test_wrong_width(self):
        with patch.object(run.leaf,'send',return_value=np.zeros((1,512),'u1')):
            with self.assertRaises(AssertionError):
                run.send(None,np.zeros((1,8),'i8'))


if __name__=='__main__':
    unittest.main()
