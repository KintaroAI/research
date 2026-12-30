import unittest
import numpy as np

import subword_second as gate


def controls():
    # First branch wins, but the second may be better or worse.
    incomplete = np.tile([1., 0.],(42,2,24,4,1))
    scores = np.tile([.6, .3, .1, .8],(42,2,24,4,1))
    tied = incomplete*0
    s,t = gate.signals(tied,scores)
    assert gate.masks(s,t)[1].all()
    s,t = gate.signals(incomplete,scores)
    np.testing.assert_allclose(s[:,0,0,0,0],[1.,.3,.6,0.])
    full,greedy,*_ = gate.tree.route(incomplete,scores)
    assert gate.tree.correct(full)[0,0,0,3] == 1
    assert gate.tree.correct(greedy)[0,0,0,3] == 0
    assert gate.tree.correct(greedy)[0,0,0,0] == 1
    assert gate.tree.correct(full)[0,0,0,0] == 0
    scores[...,2:] = -1.
    np.testing.assert_array_equal(gate.signals(incomplete,scores)[0],s)
    a,b,*_ = gate.tree.route(incomplete,scores)
    np.testing.assert_array_equal(a,b)


class Checks(unittest.TestCase):
    def test_cases(self):
        controls()

    def test_partition(self):
        x = np.arange(42*2*24*4*4).reshape(4,42,2,24,4)
        ties = np.zeros(x.shape[1:],dtype=bool)
        a,_ = gate.masks(x,ties)
        x[:,gate.TEST] = 0
        b,y = gate.masks(x,ties)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(y.all())

    def test_known_gain(self):
        keep = np.tile([True,False], (28,2,24,2))
        benefit = np.zeros((2,42,2,24,4))
        benefit[:,gate.TEST] = keep
        v = dict(full=benefit,greedy=np.zeros_like(benefit))
        p = gate.compare(v,keep)
        self.assertTrue(p['passed'])
        self.assertEqual(p['address']['over_random']['estimate'],.25)
        self.assertEqual(p['address']['over_local']['estimate'],.25)
        self.assertFalse(gate.compare(v,~keep)['passed'])

    def test_no_advantage(self):
        a = np.ones((2,42,2,24,4))
        for n in (0,1):
            p = gate.compare(dict(full=a,greedy=a),np.full((28,2,24,4),bool(n)))
            self.assertFalse(p['passed'])
            self.assertEqual(p['joint']['hindsight'],1)


if __name__ == '__main__':
    unittest.main()
