"""F620 setup controls and score and coverage checks."""
import unittest
import numpy as np
from .geometry import aligned, centered, fixtures, paths, scores, shift, spectrum


class GeometryTests(unittest.TestCase):
    def test_fixtures(self):
        self.assertTrue(all(fixtures().values()))

    def test_subset(self):
        for n in range(944,1042):
            first, other = paths("same",n)
            self.assertEqual(len(first),2*(n//16))
            np.testing.assert_array_equal(first//8, np.arange(len(first)))
            np.testing.assert_array_equal(first//8,other//8)
            self.assertTrue((abs(first-other)==4).all())
            self.assertLess(first.max(), n//16*16)

    def test_slot_scores(self):
        s=scores(np.eye(2),np.array([[1,2],[2,-1],[-1,0],[-1,2]]),2)
        np.testing.assert_array_equal(s,[[2,-1],[2,2]])
        t=shift(s[:1],s[:1,::-1])
        self.assertEqual(t["common"],0.)
        self.assertEqual(t["winner"],0.)
        self.assertAlmostEqual(t["corr"],-1.)

    def test_geometry(self):
        x = np.random.default_rng(3).normal(size=(17,11))
        z = centered(x)
        a,b = spectrum(z@z.T,17),spectrum(z.T@z,17)
        for k in a:
            self.assertAlmostEqual(a[k],b[k])
        self.assertAlmostEqual(aligned(z,z),1.)
        self.assertLess(aligned(z,np.roll(z,8,axis=0)),.8)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            spectrum(-np.eye(4),4)
        with self.assertRaises(ValueError):
            aligned(np.zeros((3,5)),np.ones((3,5)))
