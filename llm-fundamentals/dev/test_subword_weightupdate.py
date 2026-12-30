"""F401. Verify matched priors, causal timing, exact abstention and logical cost."""
import unittest
import numpy as np

import audit401
import weightupdate_probe as probe
from test_subword_streammix import StreamMix

eq = np.testing.assert_array_equal


class WeightUpdate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4012)
        self.x = dict(suffix=rng.random((5,4,32))*8,
                      **{'Tree-forced':rng.random((5,4,32))*9,
                         'Tree-accept':rng.random((5,4))>.5})

    def test_controls(self):
        self.assertEqual(probe.controls(),5)

    def test_prefix_identity(self):
        suffix = self.x['suffix'].reshape(-1,32)
        passage = self.x['Tree-forced'].reshape(-1,32)
        use = self.x['Tree-accept'].ravel()
        for rule,prior in audit401.PRIOR.items():
            both = probe.pair(self.x,'Tree',rule)
            for policy in ('Fixed','Update'):
                scores,weights = audit401.oracle(suffix,passage,use,prior,policy=='Update')
                probe.near(both[policy].reshape(-1,32),scores)
                probe.near(both['w'+policy].reshape(-1,32),weights)

    def test_abstention(self):
        changed = self.x['Tree-forced'].copy()
        original = probe.pair(self.x,'Tree','Accepted')
        changed[~self.x['Tree-accept']] += 100.
        self.x['Tree-forced'] = changed
        other = probe.pair(self.x,'Tree','Accepted')
        for k,v in original.items():
            eq(v,other[k])

    def test_cost(self):
        use = np.array([True,False,True])
        self.assertEqual(probe.positions(use,'Accepted'),3*(920+127)+191*2)
        for k in ('Equal','Calibrated'):
            self.assertEqual(probe.positions(use,k),3*(920+127+191))

    def test_delayed_weight(self):
        a = np.array([[2.,2.,2.]])
        b = np.array([[1.,3.,2.]])
        use = np.ones(1,dtype=bool)
        fixed,w = probe.mixture(a,b,use,'Equal','Fixed')
        update,v = probe.mixture(a,b,use,'Equal','Update')
        probe.near(w,[[.5,.5,.5]])
        probe.near(v,[[.5,2/3,.5]])
        eq(fixed[:,0],update[:,0])
        self.assertGreater(update[0,1],fixed[0,1])


if __name__=='__main__':
    unittest.main()
