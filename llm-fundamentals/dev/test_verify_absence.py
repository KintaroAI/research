"""F109 independent CPU checks for a changed winner, gates and idle state."""
from copy import deepcopy
import unittest

import numpy as np

import verify_absence as audit


class TestAudit(unittest.TestCase):
    def test_winner_and_fixed_child(self):
        raw = np.ones((3072,128,4))*np.log(2)
        mode = np.zeros(3072, int)
        anchors = {}
        audit.probe(raw,mode,anchors)
        raw[:,31,2] = 0.
        raw[:,32:,0] *= 3
        raw[:,32:,2] *= 2
        result = audit.probe(raw,mode,anchors)
        for key in audit.GROUPS:
            free, table = result['Free'][key], result['Table'][key]
            self.assertAlmostEqual(free['delta'],1.)
            self.assertAlmostEqual(free['fixed_delta'],2.)
            self.assertAlmostEqual(free['winner_effect'],-1.)
            self.assertEqual(free['changed'],256 if key.startswith('end-') else 512)
            self.assertAlmostEqual(table['delta'],2.)
            self.assertEqual(table['changed'],0)

    def test_relative_pass_without_retention(self):
        row = {k:dict(delta=.04,bpc=2.) for k in audit.GROUPS}
        row['H']['delta'] = -.06
        scores = {a:{b:deepcopy(row) for b in audit.POLICIES} for a in audit.POLICIES}
        stream = {a:dict(prefixes=5,updates=[1,1,0,0],bpc=2.) for a in audit.POLICIES}
        result = audit.verdict(scores,stream)
        self.assertTrue(result['relative_pass'])
        self.assertFalse(result['Table']['overall'])
        self.assertFalse(result['cheaper_alternative'])
        for k in audit.GROUPS[:-1]:
            scores['Table']['Table'][k]['delta'] = .03
        self.assertTrue(audit.verdict(scores,stream)['cheaper_alternative'])
        scores['Table']['Free']['end-S']['bpc'] = 2.031
        self.assertFalse(audit.verdict(scores,stream)['relative_pass'])

    def test_idle_optimizer_change_rejected(self):
        before = dict(steps=[3,8],models=['a','b'],optimizers=['x','y'])
        current = dict(steps=[3,9],models=['a','c'],optimizers=['x','z'])
        audit.check_stamp(current,before,[0,1])
        current['optimizers'][0] = 'corrupt'
        with self.assertRaises(AssertionError):
            audit.check_stamp(current,before,[0,1])


if __name__ == '__main__':
    unittest.main()
