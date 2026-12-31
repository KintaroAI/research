"""F466. Conditional comparisons and disjoint pair selection."""
import unittest

import numpy as np

import keypairs_panel as panel
import keypairs_score as score
from audit466 import verify_conditional
from subword_keypairs import check_keys


class TestPairs(unittest.TestCase):
    def test_order(self):
        keys = np.array([[7,5],[1,3],[7,5],[5,7],[1,3],[1,3],[5,7],[3,1]],dtype='u2')
        np.testing.assert_array_equal(panel.pair_groups(keys),[[0,2],[1,4],[3,6]])
        reject = np.zeros(12,bool)
        reject[[0,1,5,10]] = True
        idx = panel.order(reject,n=4,p=4,full=2,paired=2)
        np.testing.assert_array_equal(idx,[2,3,6,8,7,9])
        reject[2] = True
        with self.assertRaises(AssertionError):
            panel.order(reject,n=4,p=4,full=2,paired=2)

    def test_exact_condition(self):
        freq = np.arange(200)
        x = np.full((6,86),100,dtype='u2')
        x[:3,3:5] = [[3,7],[2,1],[7,3]]
        x[3:,45:47] = x[:3,3:5]
        x[3:,48:] = 1
        self.assertEqual(check_keys(x,freq),6)
        x[3,45:47] = x[3,45:47][::-1]
        with self.assertRaises(AssertionError):
            check_keys(x,freq)

    def test_supply(self):
        score.checks()
        def price(v):
            return np.full((64,16),float(v))
        costs = {'JointBit':price(2.3),'JointBitSwap':price(3.1),'Rare':price(2.5),'RareLiteral':price(2.6)}
        new = np.broadcast_to(np.arange(8)>3,(64,8))
        for fail in (False,True):
            if fail:
                costs['Rare'][:,4:8] = 2.3
            e = score.effects(costs,new)
            verdict = score.decision(e,score.GATES)
            self.assertEqual(verdict,'negative' if fail else 'success')
            verify_conditional(costs,new,dict(evidence=e,beyond=verdict))


if __name__=='__main__':
    unittest.main()
