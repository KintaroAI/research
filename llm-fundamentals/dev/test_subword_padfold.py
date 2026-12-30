"""F447. Last partial batch, duplicate weight and paired outcomes."""
import unittest

import numpy as np

import padfold_probe as probe

eq = np.testing.assert_array_equal


class Controls(unittest.TestCase):
    def test_restore(self):
        x = np.arange(probe.N*2).reshape(-1,2)
        for reverse in (False,True):
            ix = probe.order(reverse)
            eq(np.sort(ix[:probe.N]),np.arange(probe.N))
            selected = x[ix]
            restored = probe.canonical(selected,ix)
            eq(restored,x)
            self.assertEqual(restored.mean(),x.mean())
            self.assertNotEqual(selected.mean(),x.mean())
            selected[-1,0] += 4
            with self.assertRaises(AssertionError):
                probe.canonical(selected,ix)

    def test_collect(self):
        x = np.zeros((probe.N,32))
        y = x.copy()
        y[1376:] += 1
        y[1100:1102] += 2
        self.assertEqual(probe.changes(x,y),[2,20])
        y[1023] += 2
        with self.assertRaises(AssertionError):
            probe.changes(x,y)

    def test_pair(self):
        a = np.ones((2,probe.N))
        t = {'Regroup':a*.03,'Wide':a*.01,'Regroup-covered':a>0,'Wide-covered':a<0}
        v = probe.bounds(t,t,1024,4471)
        self.assertEqual(v['after']['verdict'],'success')
        self.assertEqual(v['before'],v['after'])
        for k in ('present','missing','vsRecent'):
            eq(v['change'][k],np.zeros(3))


if __name__=='__main__':
    unittest.main()
