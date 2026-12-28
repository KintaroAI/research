import unittest
import numpy as np
import quiet_stories as learn
from quiet_score import measure, verdict


class TestQuiet(unittest.TestCase):
    def test_insert(self):
        plain = np.zeros((16384,1),int)
        plays = np.arange(1,2049)[:,None]
        a, flags = learn.insert(plain,plays,4)
        b, other = learn.insert(plain,plays,5)
        self.assertFalse(np.array_equal(flags,other))
        self.assertFalse(plain.any())
        np.testing.assert_array_equal(np.sort(a[flags,0]),plays.ravel())
        self.assertEqual(flags[4068:12260].reshape(8,-1).sum(axis=1).tolist(),
                         [32,96,160,224,288,352,416,480])

    def test_second_only(self):
        raw = np.zeros((600,128))
        raw[[256,383]] = 1
        raw[273,:32] = 1
        labels = np.zeros(600,bool)
        result,_ = measure(raw,labels)
        self.assertEqual(result['pair'],[257,384])
        self.assertEqual(result['true'],0)
        raw[383] = 0
        raw[384] = 1
        self.assertIsNone(measure(raw,labels)[0]['twice'])

    def test_deadline(self):
        a = dict(first=4196,early=1,twice=4196,eighth=4311)
        b = dict(first=None,twice=None)
        rows = dict(q=b,m=a)
        self.assertTrue(verdict(rows,'twice')['passed'])
        self.assertEqual(verdict(rows,'twice')['eligible'],0)
        b['twice'] = 9966
        self.assertFalse(verdict(rows,'twice')['passed'])
        b['twice'] = None
        for a['twice'] in (4195,4197,None):
            self.assertFalse(verdict(rows,'twice')['passed'])

    def test_labels_cannot_change_alarms(self):
        raw = np.random.default_rng(11).uniform(size=(1000,128))
        raw[[578,641]] += 3
        for y in (np.zeros(1000,bool),np.ones(1000,bool)):
            r,_=measure(raw,y)
            self.assertEqual(r['twice'],642)
            self.assertEqual(r['rolling'],579)
