"""F139. Reweighting, eligibility, forecast accounting and seed gates."""
import unittest

import numpy as np

import return_score as rs


class Scores(unittest.TestCase):
    def test_skip_on_threshold(self):
        raw = np.ones((2,128,2))
        raw[:,32:,0] = 0.
        bpc,calls,shared,winner = rs.score(raw,1,1/rs.LOG)
        np.testing.assert_array_equal(winner, 0)
        np.testing.assert_array_equal(calls, 1)
        np.testing.assert_array_equal(shared, 0)
        np.testing.assert_array_equal(bpc[:,2], bpc[:,3])
        np.testing.assert_array_equal(bpc[:,1], bpc[:,4])

    def test_crossing_included(self):
        raw = np.ones((1,128,2))
        raw[0,32:,1] += rs.LOG*9
        bpc, calls, shared, _ = rs.score(raw,0,0.)
        self.assertEqual(calls[0],2)
        self.assertEqual(shared[0],1)
        self.assertAlmostEqual(bpc[0,2],1/rs.LOG+(1-np.log2(1+2**-9))/96)

    def test_early_stories_and_targeted_times_excluded(self):
        rng = np.random.default_rng(1)
        shape = (96,2,320)
        bpc = np.zeros((*shape,5))
        bpc[:,:,:64,:] = 100.
        changed = np.zeros((96,320),bool)
        changed[:,64::32] = True
        sparse = rng.integers(2,size=96)
        for i,s in enumerate(sparse):
            bpc[i,s,64,3] = .2
            bpc[i,s,64,2] = .04*(i//8%2)
        elapsed = np.full((96,2,9,3,3),100)
        elapsed[:,:,:8,:,1:] = 50
        elapsed[:,:,8,:,1:] = 1000
        x = rs.report(changed,sparse,bpc,np.ones(shape,int),np.zeros(shape,int),
                      np.zeros(shape,bool),elapsed)
        self.assertEqual(x['timing']['Plain']['saved'][2],.5)
        self.assertEqual(x['timing']['First']['saved'][2],-9.)
        self.assertAlmostEqual(x['groups']['all']['First'][2],.02)
        self.assertTrue(x['decision']['Prefix']['pass'])
        self.assertFalse(x['decision']['Invite']['quality'])
        self.assertEqual(x['groups']['all']['saved']['Sparse'], [0.,.375,.5])
