import unittest
import numpy as np

from protect_return import (alarm_time, clocks, exchanged, first_trial, HISTORY,
                            DURATION, OFFSETS, N, SWAP)
from protect_score import assign, charges, reduce


class ProtectionTests(unittest.TestCase):
    def test_alarm_needs_both_windows(self):
        a = np.zeros(HISTORY+32,dtype=int)
        self.assertIsNone(alarm_time(a))
        a[-24:]=1
        self.assertEqual(alarm_time(a),32)
        a[32:96]=1
        self.assertIsNone(alarm_time(a))
        a[95]=0
        self.assertEqual(alarm_time(a),32)
        self.assertEqual(alarm_time(np.r_[a,np.repeat(2,500)]),32)

    def test_only_one_post_start_winner_needed(self):
        a = np.r_[np.zeros(265,int),np.ones(24,int)]
        self.assertEqual(alarm_time(a),1)
        self.assertIsNone(alarm_time(np.r_[a[:-1],0]))

    def test_saves_and_eligibility_differ(self):
        kept, active = clocks(63,128)
        self.assertEqual(kept['Recent'],0)
        self.assertEqual(kept['Now'],63)
        self.assertEqual(active['Recent'],63)
        self.assertEqual(kept['Trial'],64)
        self.assertEqual(active['Trial'],128)
        self.assertEqual(clocks(64,None)[0]['Recent'],64)
        self.assertIsNone(clocks(None,None)[0]['Recent'])

    def test_eligibility_is_causal(self):
        z = np.zeros(4)
        old = np.array([6.,6.,6.,6.]), z
        new = np.array([4.,5.,2.,3.]), z+1
        back = np.array([0.,4.,2.,2.]), z+2
        loss, choice, floor = assign(old,new,back,np.arange(4)>=1,2)
        np.testing.assert_array_equal(choice,[0,0,1,2])
        np.testing.assert_array_equal(loss,choice)
        np.testing.assert_array_equal(floor,z+1)
        np.testing.assert_array_equal(assign(old,new,(back[0],z-1),np.arange(4)>=1,2)[1],choice)

    def test_trial_reads_only_last_suffixes(self):
        moving = np.ones((192,128))
        trial = np.ones((3,32,128))
        trial[0,:,:32]=20
        trial[1,:,32:]+=0.029*np.log(2)
        self.assertIsNone(first_trial(moving,trial))
        trial[2,:,32:]+=0.031*np.log(2)
        self.assertEqual(first_trial(moving,trial),192)

    def test_spelling_positions(self):
        x = np.full((N+HISTORY,129),ord('o'),np.uint8)
        for case,n in OFFSETS.items():
            y = exchanged(x,np.array(list(SWAP),np.uint8),case)
            delta = np.flatnonzero(y[:,0]!=x[:,0])
            changed = [] if case=='Plain' else np.arange(n+HISTORY,n+HISTORY+DURATION)
            np.testing.assert_array_equal(delta,changed)
            self.assertTrue((y[delta]==ord('i')).all())

    def test_clock_cost(self):
        kept,active = clocks(68,128)
        state = dict(active=active,kept=kept)
        mask = np.ones((N+HISTORY,4),bool)
        recent = charges(mask,state,'Recent')
        self.assertEqual(recent['writes'],2)
        self.assertEqual(recent['active'],N-68)
        self.assertEqual(charges(mask,state,'Trial')['trial_rows'],64)
        self.assertEqual(charges(mask,state,'None')['base_targets'],N*256)
        state['active']['Recent']=N
        self.assertEqual(charges(mask,state,'Recent')['writes'],513)

    def test_nats_to_bits(self):
        values = np.full((3,128),np.log(2))
        prefix, suffix = reduce(values)
        np.testing.assert_allclose(prefix,32)
        np.testing.assert_allclose(suffix,1)
