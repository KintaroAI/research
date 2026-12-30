"""F254 CPU tests. Keep training windows, optimizer schedule and decision checks fixed."""
from hashlib import sha256
from unittest.mock import patch
import unittest

import numpy as np
import torch

import audit254
import path_learn as learn


class Learn(unittest.TestCase):
    def test_filter(self):
        source = {s:dict(order=sha256(learn.train.schedule(s)).hexdigest()) for s in learn.SEEDS}
        windows = learn.schedule(source)
        np.testing.assert_array_equal(windows,audit254.schedule())
        prior = set(np.concatenate([learn.train.schedule(s) for s in learn.SEEDS]))
        self.assertEqual(len(set(windows)),1000)
        self.assertFalse(prior.intersection({2*i+k for i in windows for k in (0,1)}))

    def test_stride(self):
        with patch.object(learn,'L',4),patch.object(learn,'STEPS',3):
            raw = np.arange(400001).astype('u1')
            result = learn.rows(raw,np.array([2,3,0]))
            self.assertEqual(tuple(result.shape),(3,1,5))
            self.assertEqual(result[:,0].tolist(),[list(range(8,13)),list(range(12,17)),list(range(5))])
            with self.assertRaises(AssertionError):
                learn.rows(raw,np.array([4,3,3]))

    def test_requalify(self):
        baseline = {s:dict(Dense=dict(bpb=.75)) for s in learn.SEEDS}
        current = {s:dict(both=64,bpb=.8,median=1.) for s in learn.SEEDS}
        self.assertTrue(learn.qualified(current,baseline))
        for key,value in [('both',63),('median',0),('bpb',.801)]:
            bad = dict(current,**{'1461':dict(current['1461'],**{key:value})})
            self.assertFalse(learn.qualified(bad,baseline))

    def test_short(self):
        ref = dict(windows=[.7]*32)
        with patch.object(learn.study,'install'),patch.object(learn.study.kernel,'precision'), \
                patch.object(learn.study,'loss') as loss:
            for value,ok in ((.709,True),(.711,False)):
                loss.return_value = np.repeat(value,32)
                r = learn.text(None,None,'Recent',{8192:[0,0,0]},ref,None)
                self.assertEqual(ok,r['passed'])

    def test_precision(self):
        for p in (1,4):
            y,g = learn.recent.derivative(p,device='cpu',length=2048)
            self.assertLess(max(y,*g),.05)

    def test_order(self):
        self.assertEqual(set(learn.ORDER),{(s,a) for s in learn.SEEDS for a in ('Dense','Recent')})
        self.assertEqual(learn.T*2,learn.L)
        self.assertEqual(learn.STEPS,1000)


if __name__=='__main__':
    unittest.main()
