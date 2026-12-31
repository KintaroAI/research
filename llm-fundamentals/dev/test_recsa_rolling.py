import unittest
import numpy as np
import recsa_rolling as task


class Rolling(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual([task.depth(i,5) for i in (1,8,9,64,512,4096,8192)],[1,2,1,3,4,5,5])
        self.assertEqual(task.depth(4096,3),3)
        self.assertEqual(len(task.layouts(np.empty(65537*8))),33)

    def test_prefix(self):
        ref = np.arange(16)
        self.assertEqual(task.prefixes(ref,ref),16)
        self.assertEqual(task.prefixes(ref,ref+1),0)
        self.assertEqual(task.prefixes(ref,ref%9),9)

    def test_noise(self):
        g = task.draws(1,32)
        a = task.draws(2,32)
        self.assertFalse(np.allclose(g,a))
        np.testing.assert_array_equal(task.draws(1,32),g)
        self.assertTrue(abs(float(g.std())-np.pi*.85/np.sqrt(6))<.01)


if __name__=='__main__':
    unittest.main()
