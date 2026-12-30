import unittest
import numpy as np
import direction_probe as d


class TestDirection(unittest.TestCase):
    def test_controls(self):d.controls()

    def test_weights(self):
        keep=np.ones(2048,bool)
        keep[1::4]=False
        row=np.zeros((2048,2))
        row[::4]=1.
        check=d.interval(row,keep)
        self.assertEqual(check['estimate'],1/3)
        np.testing.assert_allclose(check['ci95'],1/3)

    def test_distractor(self):
        y=np.eye(512)[:64].reshape(-1,4,512)
        p=y[:,[1,0,3,2]]
        b=d.score(p,p,y)
        self.assertEqual(b['other'].mean(),1.)
        self.assertEqual(b['near'].mean(),1.)
        p[:8]=np.roll(p[:8],-1,axis=0)
        b=d.score(p,p,y)
        self.assertEqual(b['other'].mean(),.5)


if __name__=='__main__':unittest.main()
