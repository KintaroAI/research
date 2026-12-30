"""Synthetic CPU checks for F261. No data fitting or checkpoint reads."""
from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import audit261
import subword_prior as prior
from subword_codec import Codec
from subword_model import WORDS


class Prior(unittest.TestCase):
    def test_install(self):
        torch.manual_seed(2581)
        donor = Codec('Mean').base.state_dict()
        torch.manual_seed(2591)
        recipient = Codec('Vector')
        before = recipient.positions.clone()
        saved = recipient.base.table.weight[WORDS:].clone()
        untouched = donor['table.weight'].clone()
        self.assertFalse(torch.equal(untouched[WORDS:],saved))
        prior.install(recipient,donor)
        self.assertTrue(torch.equal(before,recipient.positions))
        self.assertTrue(torch.equal(untouched,donor['table.weight']))
        self.assertTrue(torch.equal(saved,recipient.base.table.weight[WORDS:]))
        for k,p in recipient.base.state_dict().items():
            if k == 'table.weight':
                p = p[:WORDS]
                expected = donor[k][:WORDS]
            else:
                expected = donor[k]
            self.assertTrue(torch.equal(p,expected))

    def test_center_ties_and_pairs(self):
        # Retain all eight objects except one lost to the overlap screen.
        groups = [(a,b,i) for a,b in combinations(list('ABCDEFGHIJKL'),2) for i in range(8)][1:]
        panel = SimpleNamespace(groups=groups)
        rng = np.random.default_rng(261)
        shape = (len(groups),4,2,2,7)
        def data():
            raw = dict(vectors=rng.normal(size=shape),center=rng.normal(size=(2,7)))
            raw['vectors'][::4,2,1] = raw['center']
            raw['vectors'][::7,1,0] = raw['vectors'][::7,1,1]
            return raw
        now, old = data(), data()
        result = prior.paired(panel,now,old,.50,.625)
        a, b = [audit261.balances(x['vectors'],x['center']) for x in (now,old)]
        np.testing.assert_array_equal(a,prior.balance(now))
        expected = audit261.effects(groups,a-b)
        self.assertEqual(dict(exact=-.125,**expected),result)
        unchanged = prior.paired(panel,now,now,.625,.625)
        for k in ('same_order','opposite_order','all'):
            self.assertEqual(unchanged[k]['ci95'],[0.,0.])

    def test_mention_order(self):
        # Direction alone wins across all frames, mention order alone reverses half.
        x = np.broadcast_to(np.eye(2)[None,None,:,None,:],(4,4,2,2,2)).copy()
        raw = dict(vectors=x,center=np.zeros((2,2)))
        np.testing.assert_array_equal(prior.balance(raw),np.ones((4,3)))
        x[:,1::2] = x[:,1::2,::-1].copy()
        np.testing.assert_array_equal(prior.balance(raw),np.tile([.5,1.,0.],(4,1)))
        x.fill(0.)
        np.testing.assert_array_equal(prior.balance(raw),np.full((4,3),.5))

    def test_thresholds(self):
        def group():
            return dict(half_credit=dict(estimate=.60,ci95=[.51,.71]),
                        near_minus_far=dict(ci95=[.01,.08]))
        metric = dict(retrieval={k:group() for k in ('same_order','opposite_order')})
        delta = dict(exact=-.01,opposite_order=dict(estimate=.05,ci95=[.01,.09]))
        self.assertTrue(prior.qualifies(metric,delta))
        self.assertFalse(prior.qualifies(metric,dict(delta,exact=-.0101)))
        self.assertFalse(prior.qualifies(metric,dict(delta,opposite_order=dict(estimate=.049,ci95=[.01,.08]))))
        self.assertFalse(prior.qualifies(metric,dict(delta,opposite_order=dict(estimate=.06,ci95=[0.,.08]))))
        metric['retrieval']['same_order']['half_credit']['ci95'][0] = .5
        self.assertFalse(prior.qualifies(metric,delta))


if __name__ == '__main__':
    unittest.main()
