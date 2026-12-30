"""F371. Test position separation, direction and preservation tests."""
import unittest
import numpy as np
import longpiece_probe as probe


class Test(unittest.TestCase):
    def test_orientation(self):
        probe.controls()

    def test_excerpts(self):
        w=np.tile(np.arange(224),(24,1))
        for gap in (0,16):
            x=probe.prepare(w,probe.task.PATHS,gap)['ids']
            for row,p in zip(x,probe.task.PATHS,strict=True):
                for piece,j in zip(row,p.tolist(),strict=True):
                    np.testing.assert_array_equal(piece,32+j*(32+gap)+np.arange(32))

    def test_intact(self):
        v=np.ones((24,4,32),dtype=int)
        a=dict(ids=v,read=v.copy(),perm=probe.task.PATHS)
        a['read'][0,0,0]=0
        for k in probe.METHODS:a[k]=np.zeros((24,4,4))
        s=probe.measure(a)
        self.assertEqual(s['methods']['Original']['count'],1)
        self.assertEqual(s['methods']['Original']['intact'],0)
        self.assertEqual(s['recovery']['intact'],23)


if __name__=='__main__':unittest.main()
