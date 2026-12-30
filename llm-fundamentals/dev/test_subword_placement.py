import unittest
import numpy as np
import placement_probe as probe


class Checks(unittest.TestCase):
    def test_design(self):
        a,b=probe.design()
        np.testing.assert_array_equal(np.sort(a),np.arange(64))
        for start in (0,32):
            m=np.sort(b[:,start:start+32],axis=1)
            assert (m==np.arange(32)//4).all()

    def test_thresholds(self):probe.controls()

    def test_reads(self):
        x=np.ones((50688,16))
        y=x.copy()
        y[:1536,0]=0
        y[1536::2,1]=0
        self.assertEqual(probe.reads(x,y,np.ones(1536,int)),
                         dict(word=1.,intact=0.,edited=.5,token=31/32))


if __name__=='__main__':unittest.main()
