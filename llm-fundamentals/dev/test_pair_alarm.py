from unittest import TestCase
import math
from pair_alarm import Alarm, assess


class TestPair(TestCase):
    def test_no_incomplete_window(self):
        for width in (128,512):
            a=Alarm(width)
            for j in range(width+3):
                self.assertIsNone(a.observe(1,2))
            self.assertEqual(a.observe(2,1),[1.,0.,1.,1.1,1.-1.1])
            self.assertIsNone(a.first)

    def test_take_better_branch_for_each_excerpt(self):
        alarm=Alarm(128)
        for i in range(132):
            ans=alarm.observe(2 if i%2 else 10,10 if i%2 else 2)
        self.assertEqual(ans[:3],[2.,0.,2.])
        self.assertIsNone(alarm.first)

    def test_strict_and_latched(self):
        alarm=Alarm(128)
        for _ in range(128):
            alarm.observe(1,3)
        for _ in range(4):
            alarm.observe(1.1,2)
        self.assertIsNone(alarm.first)
        alarm.observe(2,2)
        self.assertEqual(alarm.first,133)
        alarm.observe(3,3)
        self.assertEqual(alarm.first,133)

    def test_population_sd_disjoint(self):
        a=Alarm(512)
        for j in range(512):
            a.observe(j%2*2,3)
        for j in range(4):
            row=a.observe(4.,5.)
        self.assertEqual(row,[1.,1.,4.,4.,0.])
        self.assertIsNone(a.first)

    def test_two_independent_continuations(self):
        pair=[[2.]*2700,[3.]*2700]
        report=assess(128,pair,{"H":[[2.]*20]*2,"X":[[4.]*20]*2})
        self.assertTrue(report["passed"])
        self.assertIsNone(report["segments"]["H"]["first"])
        self.assertEqual(report["segments"]["X"]["first"]["recent"],[2.,2.,2.,4.])
        self.assertEqual(report["segments"]["X"]["first"]["row"],1)

    def test_false_prefix_disqualifies(self):
        p=[1.]*3000
        p[2500]=4.
        z=assess(512,[p,p],{"H":[[1.]*20]*2,"X":[[4.]*20]*2})
        self.assertFalse(z["passed"])
        self.assertEqual(z["segments"]["X"]["latched"],2501)

    def test_late_alarm_fails(self):
        for lag in (15,16):
            z=assess(128,[[1.]*2700]*2,{"H":[[1.]*20]*2,"X":[[1.]*lag+[5.]]*2})
            self.assertEqual(z["passed"],lag==15)

    def test_reject_invalid(self):
        for val in (math.nan,math.inf):
            with self.assertRaises(ValueError):
                Alarm(128).observe(val,1)
