import unittest
import numpy as np
import recsa_compact as run


class TestCompact(unittest.TestCase):
    def test_limits(self):
        run.limits()

    def test_one_change(self):
        z = np.zeros((8,1,256))
        logs = np.zeros((8,2,256,4,4,2,8),'i')
        logs[0,1,0,3,0,1,2] = 1
        result = run.task.measures(dict(kl=z,yes=z==0,loss=np.stack([z,z],1),paths=logs),dict(bytes=4),4)
        self.assertEqual(result['levels'],[0,1])
        self.assertEqual(result['same']['count'],2047)
        self.assertTrue(all(run.verdict(result).values()))


if __name__=='__main__':
    unittest.main()
