"""F307. Controlled branch decisions and order-aware scoring."""
import unittest

import numpy as np

import descent_probe as p


def fixtures():
    q = np.tile(np.eye(4), (42, 2, 1, 1))
    targets = p.candidates(q)
    child = p.scores(q, targets)
    half = child.reshape(*child.shape[:-1],2,2).sum(-1)
    return child, half


def controls():
    c, h = fixtures()
    policies, hop = p.labeled(c, h)
    assert hop.min() == 1
    for k, v in policies.items():
        expected = dict(RandomHalf=.5, Uniform=.25).get(k, 1.)
        np.testing.assert_array_equal(p.correct(v), expected)
    bad, wrong = p.labeled(c, 1-h)
    assert wrong.max() == 0 and p.correct(bad['Greedy']).max() == 0
    assert p.correct(bad['Expanded']).min() == 1
    ties, _ = p.labeled(c*0, h*0)
    assert p.correct(ties['Expanded']).max() == p.correct(ties['Greedy']).min() == .25
    reverse, _ = p.labeled(c[...,::-1,:], h)
    assert p.correct(reverse['Expanded']).max() == 0


class Descent(unittest.TestCase):
    def test_known(self):
        controls()

    def test_exposure(self):
        for j in range(4):
            for k in range(4):
                self.assertEqual(np.sum(p.ORDER[:,j] == k),6)

    def test_order(self):
        a = np.arange(336).reshape(42,2,4)
        self.assertEqual(p.candidates(a)[4,0,23,0],39)
        self.assertEqual(p.candidates(a)[4,1,23,1],34)

    def test_addresses_independent_of_accuracy(self):
        c, h = fixtures()
        v = p.labeled(c,h)[0]['Greedy']
        orig = np.arange(336*16).reshape(42,2,4,16)
        readings = p.candidates(orig).copy()
        readings[...,0,-1] = -1
        markers = np.zeros((42,2,4),dtype=int)
        scores = p.assess(v,readings,orig,markers)
        self.assertEqual(scores['address']['estimate'],1)
        self.assertEqual(scores['joint']['estimate'],.75)
        self.assertEqual(scores['marker']['estimate'],1)

    def test_repeated_orders_give_one_observation(self):
        c, h = fixtures()
        c[0] = 0
        performance = p.interval(p.correct(p.route(h,c)[0]))
        self.assertEqual(performance['episodes'],[.25]+[1.]*41)

    def test_tied_branch(self):
        c, h = fixtures()
        policies, _ = p.labeled(c, h*0)
        np.testing.assert_array_equal(p.correct(policies['Greedy']),.5)
        np.testing.assert_array_equal(p.correct(policies['Told']),1.)


if __name__=='__main__':
    unittest.main()
