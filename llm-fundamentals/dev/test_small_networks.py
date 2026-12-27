import unittest
import numpy as np
import small_networks as sn


class Checks(unittest.TestCase):
    def test_rolling_window(self):
        d=sn.samples(b' abcdabcdz')
        self.assertEqual(d.shape,(2,9))
        self.assertEqual(d[0].tolist(),[0,1,2,3,4,1,2,3,4])
        self.assertEqual(d[1,-1],26)

    def test_router(self):
        d=sn.samples(b' abcdabcdz')
        table=sn.dispatch()
        self.assertTrue(set(np.bincount(table))=={26,27})
        fine=sn.assign(d,table,20000)
        np.testing.assert_array_equal(fine//100,sn.assign(d,table,200))
        d[:,-1]=0
        np.testing.assert_array_equal(fine,sn.assign(d,table,20000))
        self.assertEqual(sn.suffix(d[:,:8])[0],4*27**3+1*27**2+2*27+3)

    def test_schedule(self):
        for p in sn.schedule(131):
            np.testing.assert_array_equal(np.sort(p),np.arange(131))

    def test_counts(self):
        c=sn.Counts()
        self.assertAlmostEqual(c.loss(1,4),np.log2(27.))
        c.add([1,1,3],[4,4,3])
        self.assertAlmostEqual(c.loss(1,4),np.log2(4.7/2.1))
        self.assertEqual(int(c.totals[1]),2)

    def test_gate(self):
        def item(s,g,old):
            return dict(complete=True,checks=dict(S4={'S':s},G4=dict(S=old,G=g)))
        arms={'200':item(2,2,3),'20000':item(2,2,2.9)}
        self.assertTrue(sn.decisions(arms)['passed'])
        arms['20000']=item(2.2,2,2.9)
        self.assertFalse(sn.decisions(arms)['passed'])
