"""F140 measurements. Check the irrecoverable cost, thresholds and blind assignments."""
import unittest

import numpy as np

import chance_score as s


class Calls(unittest.TestCase):
    def test_cost_before_catchup_stands(self):
        raw = np.ones((1,128,2))
        raw[:,32:64,0] = 3.
        raw[:,64:,0] += 9*s.LOG
        bits,bill,call,shared,w,late = s.on_stream(raw,0,9.,0.)
        self.assertEqual((call[0], shared[0], w[0], late[0]),(64,1,0,1))
        self.assertEqual(bill[0,3],193)
        self.assertAlmostEqual(bits[0,3],(160/s.LOG+1-np.log2(1+2**-9))/96)

    def test_tied_at_cutoff_and_no_release(self):
        raw = np.ones((2,128,2))
        raw[1,32:64] *= 2
        _,bill,call,d,_,_ = s.on_stream(raw,0,2.,1/s.LOG)
        np.testing.assert_array_equal(call,[0,64])
        np.testing.assert_array_equal(d,[0,64])
        np.testing.assert_array_equal(bill[:,3],[128,256])

    def test_blind_only_post_warmup_skips(self):
        call = np.full((1,2,66),64)
        call[:,:,64:] = [[32,64],[0,0]]
        bpc = np.zeros((1,2,66,7))
        bpc[...,4] = (call!=32)*3
        costs = bpc.copy()*2
        self.assertEqual(s.blind(call,bpc,costs),1/3)
        np.testing.assert_array_equal(bpc[0,:,64:,4],[[0,1],[1,1]])
        np.testing.assert_array_equal(costs[0,:,64:,4],[[0,2],[2,2]])

    def test_initially_invited_unchanged(self):
        raw = np.random.default_rng(123).random((10,128,2))
        bits,bill,call,*_ = s.on_stream(raw,1,0.,0.)
        np.testing.assert_array_equal(call,32)
        for x in (bill,bits):
            np.testing.assert_array_equal(x[:,2],x[:,3])
