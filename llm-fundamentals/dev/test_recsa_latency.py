import unittest
import recsa_latency as run


class TestCacheTiming(unittest.TestCase):
    def test_cases(self):
        run.identities()

    def test_asymmetric(self):
        a = [2.,2.,2.,2.,1.,2.]
        b = [1.,2.,2.,2.,2.,1.]
        self.assertEqual(run.decision([a,b]),dict(decision='inconclusive',crossing=None))
        self.assertEqual(run.decision([a,a]),dict(decision='negative',crossing=262144))

    def test_incomplete(self):
        self.assertRaises(AssertionError,run.decision,[[2.]*6,[2.]*5])


if __name__=='__main__':
    unittest.main()
