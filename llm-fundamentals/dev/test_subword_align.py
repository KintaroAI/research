"""No GPU needed to exercise the map and the experimental controls."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

import subword_align as task


class Alignment(unittest.TestCase):
    def test_decisions(self):
        task.controls()

    def test_anchors(self):
        stream = np.tile(np.arange(1000,dtype='u2'),4)
        out = task.examples(stream,np.arange(20),128)
        self.assertEqual(128,len(set(map(bytes,out['ids']))))
        self.assertGreaterEqual(out['ids'].min(),20)
        np.testing.assert_array_equal(out['ids'],stream[out['starts'][:,None]+np.arange(8)])
        with self.assertRaises(AssertionError):
            task.examples(stream,np.arange(1000),128)

    def test_bias(self):
        u = np.random.default_rng(1)
        x = u.normal(size=(2560,2,256))
        d = task.panel.directions(x)
        a = np.vstack([np.eye(512),np.zeros(512)])
        plain,delta = task.apply(a,d,x,x)
        a[-1] = 1
        offset,new = task.apply(a,d,x,x)
        self.assertFalse(np.array_equal(plain['Old_wire'],offset['Old_wire']))
        np.testing.assert_array_equal(delta,new)
        for k in task.previous.METHODS:
            np.testing.assert_array_equal(plain[k+'_wire'],offset[k+'_wire'])
            norms = np.linalg.norm(task.panel.values(offset[k+'_wire'],None),axis=2)
            np.testing.assert_allclose(norms,1,atol=.0005,rtol=0)

    def test_map_reload(self):
        a = np.zeros((513,512),dtype='<f4')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'map'
            m = task.saved(path,a,False)
            np.testing.assert_array_equal(m,task.saved(path,a,True))
            self.assertEqual(path.stat().st_size,1050624)
            with self.assertRaises(AssertionError):
                task.saved(path,a+1,True)

    def test_singular(self):
        x = np.ones((128,64))
        a = task.estimate(x,-x,'Small')
        np.testing.assert_array_equal(x@a[:-1]+a[-1],-x)


if __name__=='__main__':
    unittest.main()
