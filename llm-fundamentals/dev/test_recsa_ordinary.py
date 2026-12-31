import unittest
import numpy as np
from recsa_ordinary import status,identities,task


class TestOrdinary(unittest.TestCase):
    def test_examples(self):
        identities()

    def test_upper_bound(self):
        self.assertEqual(status(True,[0.,-.001,.003],[.001,0,.01]),'inconclusive')

    def test_rows(self):
        x = np.arange(16385)
        pos = np.arange(24,24+len(task.STOP))
        pos[0] = -1
        a,b = task.splice(x,dict(pos=pos))
        self.assertTrue(np.array_equal(a[0],b[0]))
        np.testing.assert_array_equal(a[:,-1],task.STOP)
        np.testing.assert_array_equal(b[1:,-57],pos[1:])
        np.testing.assert_array_equal(a[:,-32:],b[:,-32:])


if __name__=='__main__':
    unittest.main()
