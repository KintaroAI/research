import unittest
from live_arrivals import identity
from arrivals_score import classify


class Cases(unittest.TestCase):
    def test_audit_windows(self):
        import numpy as np
        import verify_arrivals as v
        self.assertEqual(v.common_points(), [4068,12260,16384])
        flags = np.zeros(16384, bool)
        flags[12260-2048:12260] = True
        q = v.twice.v.periods('Fresh', v.label_window(flags))
        self.assertEqual(len(q['play']), 2048)
        self.assertEqual(len(q['return']), 4124)
        self.assertEqual(q['return'][-1], 16383)
        flags[-1], flags[12259] = True, False
        self.assertRaises(AssertionError, v.label_window, flags)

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
