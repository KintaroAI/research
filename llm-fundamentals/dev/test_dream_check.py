import unittest
import numpy as np
from dream_check import assess, choose, cost, grade


class TestDream(unittest.TestCase):
    def test_draw(self):
        p=np.tile([0., .25, .75], (3,1))
        self.assertEqual(choose(p,np.array([0.,.25,.99])).tolist(), [1,2,2])

    def test_scoring_axes(self):
        x=np.full((2,64,2,128), np.log(4.))
        x[1]=np.log(2.)
        np.testing.assert_allclose(cost(x), [2.,1.])

    def test_mixture(self):
        x=np.full((2,1,2,1),np.log(2.))
        x[:,:,1]=np.log(4.)
        np.testing.assert_allclose(cost(x), [-np.log2(.375)]*2)

    def test_first_probability(self):
        x=np.array([[[[1.],[3.]]], [[[3.],[1.]]]])
        self.assertAlmostEqual(*cost(x))

    def test_boundaries(self):
        self.assertEqual(grade(.03,.03,.03),'quiet')
        self.assertEqual(grade(.15,.151,.15),'miss')
        self.assertEqual(grade(.151,.15,.15),'false')

    def test_peak_is_change(self):
        r=assess([3.,1.],[2.9,1.2],.2)
        self.assertAlmostEqual(r['peak'],.2)
        self.assertEqual(r['grades']['0.15'],'hit')
