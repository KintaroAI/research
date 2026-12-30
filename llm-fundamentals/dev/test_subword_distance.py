"""F366. Check rankings, hidden gaps, mixture and retention limits."""
import unittest
import numpy as np
import distance_probe as task


class TestGaps(unittest.TestCase):
    def test_order(self):task.controls()
    def test_hidden(self):
        starts=np.arange(32)[:,None]*112+np.arange(112)
        near=starts[:,24:88]
        mask=np.arange(32)<16
        a=task.diets(starts,near,mask)
        np.testing.assert_array_equal(a['Far'][0,:64].reshape(4,16)[:,0],[0,32,64,96])
        np.testing.assert_array_equal(a['Blend'][:16],a['Near'][:16])
        np.testing.assert_array_equal(a['Blend'][16:],a['Far'][16:])
        np.testing.assert_array_equal(a['Near'][:,64:],a['Far'][:,64:])


if __name__=='__main__':unittest.main()
