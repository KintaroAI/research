"""CPU tests of F319's physical controls, effects and decision."""
import unittest
import numpy as np
import subword_tight as study


class Tight(unittest.TestCase):
    def test_symbols(self):
        study.boundaries('cpu')

    def test_thresholds(self):
        study.controls()

    def test_paired(self):
        a = np.zeros((2048,64),dtype='<u2')
        b = a.copy()
        b[:,0] = 1
        out = study.differences(a,a,b,b)
        for k in ('initial','original'):
            self.assertEqual(out[k],dict(delta=1/64,ci95=[1/64]*2))
        self.assertEqual(out['exact'],dict(delta=1.,ci95=[1.]*2))

    def test_shape(self):
        x = np.ones((2048,64))
        with self.assertRaises(AssertionError):
            study.differences(x,x[:1],x,x)


if __name__=='__main__':
    unittest.main()
