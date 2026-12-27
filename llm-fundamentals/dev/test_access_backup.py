import unittest
import numpy as np
import access_backup as ab


class ActivationTest(unittest.TestCase):
    def setUp(self):
        self.start = ab.State((.25,.75,0.))
        self.raw = np.full((128,3),2.)
        self.never = np.full(128,2.)

    def test_shadow_and_sleep(self):
        self.raw[:8,2] = 0.
        cost,_,votes,checks = ab.play('check',0,self.start,self.raw,self.never,0)
        np.testing.assert_array_equal(votes, [False]+[True]*4+[False]*11)
        np.testing.assert_array_equal(np.flatnonzero(checks),[0,4,8,12])
        np.testing.assert_allclose(cost,2.)
        self.assertEqual((votes|checks).sum(),7)

    def test_hidden_forecasts(self):
        self.raw[:,2] = np.nan
        self.raw.reshape(-1,8,3)[2::4,:,2] = 4.
        cost,_,votes,_ = ab.play('check',16,self.start,self.raw,self.never,1)
        self.assertFalse(votes.any())
        np.testing.assert_allclose(cost,2.)

    def test_split_both_siblings(self):
        self.raw[0,2] = 1.
        for i,weight in enumerate(self.start.prob[:2]):
            score,_,_,_ = ab.play('always',0,self.start,self.raw,self.never,i)
            self.assertAlmostEqual(score[0],-np.log2(.25+.125*weight))

    def test_state_carries_across_boundaries(self):
        rng = np.random.default_rng(11)
        self.raw[:] = rng.uniform(.1,4,self.raw.shape)
        for r in ('always','never','check','clock'):
            for phase in ab.PHASES:
                all_scores,finish,_,_ = ab.play(r,phase,self.start,self.raw,self.never,1)
                for at in (8,32,64,120):
                    a,state,_,_ = ab.play(r,phase,self.start,self.raw[:at],self.never[:at],1)
                    b,final,_,_ = ab.play(r,phase,state,self.raw[at:],self.never[at:],1)
                    np.testing.assert_array_equal(np.r_[a,b],all_scores)
                    self.assertEqual(finish,final)
