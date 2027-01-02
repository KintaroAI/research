import unittest
import numpy as np

from .second import Rolling, orders, schedule


class Permissions(unittest.TestCase):
    def test_threshold(self):
        r = Rolling()
        self.assertEqual(r.observe([.8,.5]),(True,)*4)
        self.assertEqual(r.observe([.7,.6]),(False,)*4)
        self.assertEqual(r.observe([.6,.2]),(True,False,False,True))
        self.assertEqual(r.observe([.8,.6]),(False,True,True,False))

    def test_history(self):
        r = Rolling()
        for _ in range(64):
            r.observe([.8,.3])
        self.assertEqual(r.observe([.8,.3]),(False,)*4)
        for _ in range(65):
            r.observe([.4,.3])
        self.assertEqual(len(r.top),64)
        self.assertEqual(min(r.top),max(r.top))

    def test_cost(self):
        pi,toss = orders(934)
        z = schedule(np.ones((934,4)),pi[0],toss[0])
        self.assertTrue(np.all(z.sum(1)==467))
        self.assertTrue(np.all(z[5,pi[0]].reshape(-1,2).argmax(1)==toss[0]))
        with self.assertRaises(ValueError):
            orders(933)
