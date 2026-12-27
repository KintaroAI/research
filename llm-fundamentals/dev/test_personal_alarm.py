from copy import deepcopy
from math import nan,inf
import unittest

import numpy as np

from personal_alarm import CASES, Compare, ORDERS, STRESS, RULES, grade, outcomes, segment, threshold


def train(state, pattern):
    return state.apply(list(zip(*pattern,strict=True)))


class TestPersonalAlarm(unittest.TestCase):
    def test_exact_population(self):
        self.assertEqual(threshold([0.,2.]*64),4.)
        self.assertEqual(threshold([2.]*128),2.1)
        with self.assertRaises(ValueError):
            threshold([1.]*127)

    def test_warmup(self):
        a=Compare()
        for i in range(131):
            self.assertFalse(any(a.observe(1,2)[2:]))
        self.assertEqual(a.observe(2,1)[5],1)
        self.assertEqual(len(a.past[0]),128)

    def test_recent_excluded_and_fallback(self):
        a=Compare()
        train(a,[(1,4)]*127+[(4,3)]*128)
        z=train(a,[(5,6)]*4)
        self.assertEqual(z[-1,5],4)
        self.assertEqual(z[-1,3],z[-1,2])
        second=a.observe(5,6)
        self.assertEqual(second[5],0)
        self.assertEqual(second[3],threshold([1]*127+[5]))

    def test_expert_weighting_per_win(self):
        a=Compare()
        train(a,[(1,5),(5,3)]*128)
        z=train(a,[(1,5)]*3+[(5,3)])
        self.assertEqual(z[-1,2:6].tolist(),[5.,1.1,3.1,0.])
        self.assertAlmostEqual(z[-1,6],-3.5)
        self.assertAlmostEqual(z[-1,7],-.1)

    def test_ties_go_live(self):
        a=Compare()
        train(a,[(1,1)]*132)
        self.assertEqual([len(x) for x in a.past],[128,0])
        self.assertEqual(a.recent[-1],(0,1.))

    def test_zero_and_reset(self):
        a=Compare()
        train(a,[(1,3)]*128)
        self.assertEqual(train(a,[(1.1,2)]*4)[-1,7],0.)
        self.assertEqual(a.observe(1.11,2)[9],1)
        self.assertEqual(a.observe(0,2)[9],0)
        self.assertIsNone(a.first)

    def test_streak_carried_and_preempted(self):
        a=Compare()
        train(a,[(1,2)]*131+[(3,4)]*3)
        self.assertIsNone(a.first)
        copy=deepcopy(a)
        z=train(copy,[(5,6)]*3)
        meta=segment("io",copy,z,.3)["personal"]
        self.assertEqual(meta["first"],1)
        self.assertIsNone(a.first)
        self.assertEqual(copy.first,135)
        rest=train(copy,[(5,6)]*2+[(1,2)]*30)
        detail=segment("io",copy,rest,.3)["personal"]
        self.assertEqual(detail["timing"],"preempted")
        self.assertEqual(detail["grades"]["0.03"],"preempted")
        self.assertIsNotNone(detail["evidence"])

    def test_cold_banks_count(self):
        a=Compare()
        rows=train(a,[(1,2),(2,1)]*130)
        segment_data=segment("64",a,rows,None)
        self.assertEqual(segment_data["fallback"],128)
        self.assertEqual(segment_data["fallback_wins"],4*127+2)
        self.assertEqual(segment_data["scored"],129)

    def test_strict_damage_deadline(self):
        self.assertEqual(outcomes(16,.15)[1],{"0.03":"hit","0.15":"false"})
        self.assertEqual(outcomes(17,.151)[1]["0.15"],"delayed")
        self.assertEqual(outcomes(None,.03)[1]["0.03"],"quiet")
        self.assertEqual(outcomes(0,.01)[0],"preempted")

    def test_nonfinite_inputs(self):
        for v in (inf,nan,-1):
            with self.assertRaises(ValueError):
                Compare().observe(1,v)

    def test_complete_counterfactual(self):
        rows={}
        for key in CASES:
            for order in ORDERS:
                label=key+"-"+order
                rows[label]={}
                for k in RULES:
                    f=2 if key=="nt" or (key=="io" and k=="personal") else None
                    result,labels=outcomes(f,.2 if key in ("io","nt") else 0.)
                    rows[label][k]=dict(expected=None if key in STRESS else True,grades=labels,timing=result)
        self.assertTrue(grade(rows)["personal"]["useful"])
        x=deepcopy(rows)
        x["85H-SG"]["personal"]["expected"]=False
        self.assertFalse(grade(x)["personal"]["useful"])
        x=deepcopy(rows)
        x["nt-SG"]["personal"]["grades"]["0.03"]="miss"
        self.assertEqual(grade(x)["personal"]["lost_hits"],1)
        x=deepcopy(rows)
        x["mw-GS"]["personal"]["grades"]["0.15"]="false"
        self.assertEqual(grade(x)["personal"]["new_false"],1)


if __name__=="__main__":
    unittest.main()
