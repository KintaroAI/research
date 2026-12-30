"""F359. Direction, ties, ranking and panel checks."""
import unittest
import numpy as np
import ordering_probe as task


class TestOrder(unittest.TestCase):
    def test_sign(self):task.controls()
    def test_panels(self):
        x=np.tile(np.arange(224),(200,1))
        for k,w in task.panels(x,[b'x']*224):
            assert k in task.SHIFTS
            assert np.unique(w['perm'],axis=0).shape==(24,4)
            np.testing.assert_array_equal(w['ids'][:,:,0],np.array(task.SHIFTS[k])[w['perm']])


if __name__=='__main__':unittest.main()
