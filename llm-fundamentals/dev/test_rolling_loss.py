"""F125. Clock, reordered examples and decision gates."""
from copy import deepcopy
import unittest

import numpy as np

import rolling_loss as job
from rolling_score import LIVE, decision


class Clock(unittest.TestCase):
    def test_start_and_boundaries(self):
        for t in range(1,1025):
            self.assertEqual(job.due(t,'Rolling'),t>=288)
            self.assertEqual(job.due(t,'Loss'),t>=320 and t%64==0)
        self.assertEqual(job.schedule('Fresh'),(0,4068,4324,6116,12260,16384))

    def test_skip_short_excursion(self):
        losses = np.ones(1280)
        losses[320]=2.
        self.assertFalse(job.check(losses[:287]))
        self.assertFalse(job.check(losses[:320]))
        self.assertEqual(job.scan(losses,'Rolling'),321)
        self.assertIsNone(job.scan(losses,'Loss'))

    def test_same_block(self):
        losses=np.tile([1.,3.],160)
        losses[-32:]=2.9
        self.assertFalse(job.check(losses))
        losses[-32:]=2.95
        self.assertTrue(job.check(losses))
        self.assertEqual(job.scan(losses,'Loss'),320)

    def test_control_and_mix(self):
        stream=np.arange(16384)
        x=job.reorder(stream,np.arange(8191,-1,-1))
        np.testing.assert_array_equal(np.sort(x),stream)
        np.testing.assert_array_equal(x[:4068],np.r_[0:4052,16340:16356])
        np.testing.assert_array_equal(x[4068:12260],np.arange(12243,4051,-1))
        np.testing.assert_array_equal(x[12260:],np.r_[12244:16340,16356:16384])

    def test_separate_gates(self):
        d={k:dict(pair=1.) for k in LIVE}
        a={r:dict(online=deepcopy(d),probes={str(t):deepcopy(d) for t in job.schedule('Fresh')},
                  trigger=4069,cost={'targets':100}) for r in job.ARMS}
        a['Permanent']['cost']['targets']+=1
        a['Single']['probes']['16384']['play']['pair']+=.04
        for key in ('Rolling','Loss'):
            a[key]['probes']['4068']['play']['pair']+=.04
        plain=dict(Loss=None,Rolling=None)
        self.assertTrue(decision(a,plain,4068)['Rolling']['saved'])
        for t in (None,4068,4197):
            a['Rolling']['trigger']=t
            self.assertFalse(decision(a,plain,4068)['Rolling']['passed'])
        a['Rolling']['trigger']=4196
        plain['Rolling']=311
        self.assertFalse(decision(a,plain,4068)['Rolling']['timely'])
        self.assertTrue(decision(a,plain,4068)['Loss']['passed'])
        plain['Rolling']=None
        self.assertTrue(decision(a,plain,4068)['Rolling']['timely'])
        a['Rolling']['online']['return']['pair']+=.031
        self.assertFalse(decision(a,plain,4068)['Rolling']['passed'])
