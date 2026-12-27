import unittest
import numpy as np
from dream_order import shuffle, indices


class Order(unittest.TestCase):
    def test_exact_permutations(self):
        positions=indices()
        np.testing.assert_array_equal(np.sort(positions),np.tile(np.arange(1,129),(64,1)))
        self.assertEqual(len(np.unique(positions,axis=0)),64)

    def test_both_learners(self):
        x=np.tile(np.arange(129),(2,64,1))
        x[1]+=128
        x[:,:,0]=32
        y=shuffle(x)
        np.testing.assert_array_equal(y[1,:,1:]-128,indices())
        np.testing.assert_array_equal(y[0,:,1:],indices())
        self.assertFalse(np.shares_memory(x,y))
