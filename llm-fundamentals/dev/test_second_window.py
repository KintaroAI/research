import unittest

import numpy as np

import second_window as s


class Screen(unittest.TestCase):
    def setUp(self):
        self.start=np.ones(200)
        self.h=dict(live=np.ones(512),saved=np.ones(512)*2)
        self.x=dict(live=np.ones(512)*2,saved=np.ones(512)*3)

    def test_one_good_enough(self):
        trial=s.screen(self.start,self.h,self.x)
        self.assertTrue(trial['passed'])
        self.assertIsNone(trial['plain']['first'])
        self.assertEqual(trial['altered']['delay'],4)
        self.assertFalse(s.screen(self.start,self.x,self.x)['passed'])

    def test_prefix_must_be_clean(self):
        self.start[-10:]=4
        self.assertFalse(s.screen(self.start,self.h,self.x)['passed'])

    def test_late(self):
        self.x['live'][:13]=1
        trial=s.screen(self.start,self.h,self.x)
        self.assertEqual(trial['altered']['delay'],17)
        self.assertFalse(trial['passed'])

    def test_no_future(self):
        self.x['live'][5:]=9
        self.x['live'][4]=4
        choice=s.parent_check(self.x,5)
        self.assertEqual((choice['last'],choice['recent']),(1,0))
