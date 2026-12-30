"""Sampling, pairing and interpretation checks for the confirmation run."""
import unittest
import numpy as np

import subword_repeat as trial


class Repeat(unittest.TestCase):
    def test_schedule(self):
        positions,ids = trial.sample(128)
        np.testing.assert_array_equal(positions,trial.sample(128)[0])
        self.assertFalse(np.diff(np.sort(positions),axis=1).min()<1)
        self.assertEqual(len(np.unique(positions)),64)
        self.assertLess(ids.max(),10000)
        self.assertGreaterEqual(ids.min(),0)

    def test_disjoint(self):
        ix = trial.split(np.arange(2048*768))
        self.assertTrue(((ix%768>=384)&(ix%768<448)).all())

    def test_altered(self):
        starts = np.zeros((4,32),dtype='i8')
        pos,_ = trial.sample(128)
        source = np.arange(64,dtype='u2')
        rows = trial.prepare(source,starts,pos,np.full_like(pos,64))
        self.assertTrue(np.all(rows['Plain']==source))
        self.assertTrue(np.all((rows['Random']==64).sum(1)==8))
        self.assertGreater(len(np.unique(rows['Random'],axis=0)),1)

    def test_decisions(self):
        trial.controls()

    def test_pairing(self):
        a = np.zeros((25,64),bool)
        b = np.ones_like(a)
        gain = trial.comparison(a,b)
        self.assertEqual(gain['tokens'],dict(estimate=1.,ci95=[1.,1.]))
        self.assertEqual(gain['fixed'],25)
        self.assertEqual(trial.comparison(b,a)['damaged'],25)


if __name__=='__main__':
    unittest.main()
