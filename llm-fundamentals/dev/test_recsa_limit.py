import unittest
import recsa_limit as run


class TestBudget(unittest.TestCase):
    def test_guarantee(self):
        run.identities()

    def test_independent_claims(self):
        good = [.30,.01,.49]
        self.assertEqual(run.decide(True,[0,0,0],[0,0,0],good,good,[19,5,30]),
                         dict(recall='success',top='negative'))

    def test_name_loss(self):
        bad = run.decide(True,[0,0,0],[.06,.02,.08],[.25,.2,.3],[0,0,0],[24,0,44])
        self.assertEqual(bad,dict(recall='negative',top='inconclusive'))


if __name__=='__main__':
    unittest.main()
