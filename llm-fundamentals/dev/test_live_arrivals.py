import unittest
from live_arrivals import identity
from arrivals_score import classify


class Cases(unittest.TestCase):
    def test_all_pairs(self):
        self.assertEqual([identity(t)[1] for t in range(12)],['02','03']*6)
        self.assertEqual(len({identity(t)[0] for t in range(12)}),12)

    def setUp(self):
        self.good = dict(timely=True,acquire=True,retain=True,story=True,single=True,permanent=True)

    def test_pass(self):
        self.assertTrue(classify(self.good,4100,4100,True)['passed'])
        for key in self.good:
            failed = classify(dict(self.good,**{key:False}),4100,4100,True)
            self.assertEqual(failed['performance'],key=='timely')
            self.assertFalse(failed['passed'])
            self.assertFalse(failed['saved'])

    def test_first_example(self):
        self.assertFalse(classify(self.good,4099,4100,True)['timely'])
        self.assertTrue(classify(self.good,4099,4100,True)['performance'])

    def test_cost(self):
        self.assertFalse(classify(self.good,4100,4100,False)['passed'])
        self.assertFalse(classify(dict(self.good,timely=False),None,4100,True)['passed'])
