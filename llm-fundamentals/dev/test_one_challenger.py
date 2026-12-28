"""F110. Causality, access, cost, switches and the independent quality requirements."""
from copy import deepcopy
import unittest

import numpy as np

import one_challenger as oc


class TestBudget(unittest.TestCase):
    def test_count_lock_and_ties(self):
        chosen = oc.practice(np.array([3]*20+[1]*20+[2]*12+[0]*12))
        self.assertEqual(chosen,dict(counts=[12,20,12,20],Most=1,Least=0))
        with self.assertRaises(AssertionError):
            oc.practice(np.zeros(65,dtype=int))

    def test_unrestricted_challenger_and_original_tie(self):
        eligible = np.array([[1,1,0,0],[0,0,1,1],[1,1,1,1]],bool)
        prefix = np.array([[4,5,2,1, 6,7,3,0],
                           [0,1,2,3, 2,8,8,8],
                           [2,3,2,4, 2,2,2,2]],float)
        who,cost = oc.contest(prefix,eligible,dict(Most=2,Least=0))
        np.testing.assert_array_equal(who,[[0,2,0],[4,6,4],[6,2,0],[0,2,0],[7,2,0]])
        np.testing.assert_array_equal(cost,[[2,2,4],[2,2,4],[3,3,5],[3,3,5],[6,6,8]])

    def test_prefix_only(self):
        raw = np.zeros((3072,128,4),np.float32)
        raw[:,31,0] = 1
        prefix,suffix = oc.reduce(raw)
        raw[:,32:,1] = 6
        updated,other = oc.reduce(raw)
        np.testing.assert_array_equal(prefix,updated)
        self.assertAlmostEqual(other[0,1]-suffix[0,1],6/np.log(2))
        raw[0,0,0] = np.nan
        with self.assertRaises(AssertionError):
            oc.reduce(raw)


class TestScores(unittest.TestCase):
    def setUp(self):
        self.chosen = dict(Most=0,Least=1)
        scores = np.tile([2,3,4,5,1,3,4,5],(3072,1))
        self.who,self.cost = oc.contest(scores,np.ones((3072,4),bool),self.chosen)
        self.suffix = np.ones_like(scores,float)
        self.suffix[2560:,4] = .8

    def test_same_child_new_version(self):
        summary = oc.compare(self.who,self.cost,self.suffix)
        most = summary['Most']
        self.assertTrue(most['passed'])
        self.assertEqual(most['prefixes'],5*3072)
        self.assertEqual(most['forward_targets'],(5*32+128)*3072)
        self.assertEqual(most['groups']['H']['switched'],0)
        self.assertEqual(most['groups']['H']['later'],512)
        self.assertEqual(most['groups']['H']['helped'],512)
        self.assertAlmostEqual(most['groups']['H']['delta'],-.2)
        self.assertFalse(summary['Least']['passed'])
        self.assertTrue(oc.selection(summary,self.who,self.chosen)['beats_least'])

    def test_one_old_failure_vetoes_h_gain(self):
        self.suffix[2304:2560,4] += .031
        most = oc.compare(self.who,self.cost,self.suffix)['Most']
        self.assertFalse(most['passed'])
        self.assertEqual(most['worst'],'end-G')
        self.assertEqual(most['groups']['end-G']['hurt'],256)

    def test_h_must_match_current(self):
        self.who[1,2560:] = 5
        self.suffix[2560:,5] = .75
        most = oc.compare(self.who,self.cost,self.suffix)['Most']
        self.assertFalse(most['passed'])
        self.assertFalse(most['checks']['near_current'])

    def test_inconclusive_when_identical(self):
        self.who[3] = self.who[2]
        summary = oc.compare(self.who,self.cost,self.suffix)
        self.assertFalse(oc.selection(summary,self.who,self.chosen)['informative'])

    def test_both_orders_required(self):
        methods = oc.compare(self.who,self.cost,self.suffix)
        row = dict(methods=methods,selection=oc.selection(methods,self.who,self.chosen))
        cases = {o+'_Table_Table':{'65536':deepcopy(row)} for o in ('SG','GS')}
        self.assertTrue(oc.summarize(cases)['credit_counts'])
        cases['GS_Table_Table']['65536']['methods']['Most']['passed'] = False
        self.assertFalse(oc.summarize(cases)['credit_counts'])


if __name__ == '__main__':
    unittest.main()
