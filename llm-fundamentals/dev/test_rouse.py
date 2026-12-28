"""Synthetic checks for F137. Scores are natural log losses before updates."""
import unittest

import numpy as np

import rouse
import verify_rouse


class Selection(unittest.TestCase):
    def setUp(self):
        self.history = np.zeros((1025,128,2),np.float32)
        self.writes = np.zeros(1025,np.uint8)
        self.test = np.zeros((1012,128,2),np.float32)

    def test_tie_then_one_more_win(self):
        self.writes[:513] = 1
        self.history[0] = 100
        self.history[1:,:32,1] = np.arange(1024)[:,None]
        first,_ = rouse.evaluate(self.writes,self.history,self.test)
        self.assertEqual(first['rule']['busy'],0)
        self.assertEqual(first['rule']['cutoff'],0)
        self.writes[-1] = 1
        second,_ = rouse.evaluate(self.writes,self.history,self.test)
        v = np.arange(1024)/np.log(2.)
        self.assertEqual(second['rule']['wins'],513)
        self.assertEqual(second['rule']['busy'],1)
        self.assertAlmostEqual(second['rule']['cutoff'],v.mean()+v.std(ddof=1))

    def test_strict_prefix_without_other_signals(self):
        self.test[0,31,0] = 1
        self.test[1,32,0] = 9
        self.test[2,:32,1] = 1
        _,a = rouse.evaluate(self.writes,self.history,self.test)
        self.assertEqual(np.flatnonzero(a['called']).tolist(),[0])
        self.test[:,:,1] += 5
        self.test[:,32:,0] += 1
        self.history[:,32:] += 100
        _,b = rouse.evaluate(self.writes,self.history,self.test)
        np.testing.assert_array_equal(a['called'],b['called'])

    def test_equal_start_despite_prefix_and_no_suffix_lookahead(self):
        self.test[0,:32,0] = 100
        self.test[0,32:,1] = 99
        self.test[1,32:,0] = 6
        _,a = rouse.evaluate(self.writes,self.history,self.test)
        self.assertAlmostEqual(a['Rouse'][0],1/96)
        self.assertEqual(a['Rouse'][1],a['Never'][1])
        self.assertGreater(a['Never'][1],a['Always'][1])
        expected = verify_rouse.sequential(self.test[:,32:])
        np.testing.assert_allclose(expected,a['Always'],atol=1e-13)

    def test_blind_is_pooled_exact_expectation(self):
        self.test[:506,:32,0] = 1
        self.test[:,32:,0] = 1
        report,_ = rouse.evaluate(self.writes,self.history,self.test)
        s,p = (report['styles'][k] for k in ('story','play'))
        self.assertEqual((s['called'],p['called']),(506,0))
        for row in (s,p):
            b = row['bpc']
            self.assertAlmostEqual(b['Blind'],(b['Always']+b['Never'])/2)
        self.assertTrue(report['gates']['story'])
        self.assertFalse(report['gates']['play'])
        self.assertFalse(report['gates']['passed'])
        self.assertEqual(report['targets']['Rouse'],506*(128+256))
        self.assertEqual(report['targets']['Blind'],report['targets']['Rouse'])

    def test_exact_limits(self):
        styles = {'story':dict(bpc=dict(Always=1.,Rouse=1.03))}
        self.assertTrue(rouse.decide(styles,70,100)['gates']['passed'])
        self.assertFalse(rouse.decide(styles,71,100)['gates']['cost'])
        styles['story']['bpc']['Rouse'] = np.nextafter(1.03,2.).item()
        self.assertFalse(rouse.decide(styles,70,100)['gates']['passed'])

    def test_extreme_losses_and_sequential_identity(self):
        x = np.random.default_rng(137).uniform(0,20,(37,96,2))
        v = rouse.outcomes(x,1,np.ones(37,bool))
        np.testing.assert_allclose(v['Rouse'],verify_rouse.sequential(x),atol=1e-12)
        np.testing.assert_array_equal(v['Blind'],v['Always'])


if __name__ == '__main__':
    unittest.main()
