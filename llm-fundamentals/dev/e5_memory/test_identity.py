"""F651. Fixed actor overwrites and one-cycle control on fixtures only."""
import unittest

import numpy as np

from .identity_fit import permutation
from .identity_select import predict,select


class TestIdentity(unittest.TestCase):
    def test_select(self):
        words = np.eye(3,dtype=np.float32)
        ids = np.array([3,10,11],dtype=np.int64)
        slots = words[[1,2,0,2]].reshape(2,2,-1)
        choices,gap = select(slots,ids,words)
        self.assertEqual(choices.tolist(),[[10,11],[3,11]])
        self.assertEqual(gap,1.)
        tied = np.ones_like(slots)
        choices,gap = select(tied,ids,words)
        self.assertTrue((choices==3).all())
        self.assertEqual(gap,0.)
        for damaged in (np.full_like(slots,np.nan),slots*0):
            with self.assertRaises(ValueError):
                select(damaged,ids,words)

    def test_scaling(self):
        h = np.ones((3,257),np.float64)
        x = np.zeros((3,768),np.float32)
        x[:,0] = [1,2,4]
        a = np.zeros((1025,4096),np.float32)
        a[256,0] = 1
        a[-1,2048] = 5
        a[0,2048] = -2
        y = predict(h,x,3.,a)
        self.assertEqual(y[:,:,0].tolist(),[[3,3],[6,3],[12,3]])

    def test_one_cycle(self):
        p = permutation()
        seen = set()
        i = 0
        while i not in seen:
            seen.add(i)
            i = p[i]
        self.assertEqual((i,len(seen)),(0,2688))
