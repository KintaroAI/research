"""CPU fixtures for F294. No packet reader or corpus required."""
from itertools import combinations
import json
import math
import unittest
import numpy as np
import torch

import subword_reopen as runner
import subword_reopen_score as score
import audit294


def fixture(n=16):
    rng = np.random.default_rng(2941)
    ids = rng.integers(0,128,size=(n,256),dtype='<u2')
    trace = {}
    for label in ('Root','Halves'):
        top = rng.uniform(.2,1,ids.shape)
        top[0] = .5
        entropy = rng.uniform(0,5,ids.shape)
        s = score.priorities(top,entropy)
        trace[label+'Top'] = top
        trace[label+'Entropy'] = entropy
        trace[label+'Scores'] = s
        trace[label+'Order'] = np.argsort(-s,axis=-1,kind='stable').astype('u1')
    for width,p in [(256,.35),(128,.15),(64,.05),(32,.02)]:
        trace[str(width)] = (ids+(rng.random(ids.shape)<p))%128
    return ids,trace


def controls():
    logits = torch.tensor([[0.,0.,0.,0.],[math.log(3),0.,0.,0.]],dtype=torch.float64)
    top,h,*_ = runner.uncertainty(logits)
    np.testing.assert_allclose(top,[.25,.5],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(h,[2.,.5*(1+math.log2(6))],atol=1.e-12,rtol=0)
    for a,b in zip((top,h),runner.uncertainty(logits,True),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-12,rtol=0)
    priority = np.array([[3.,2,2,1],[1.,1,1,1],[0.,1e-10,3.,2.]])
    w = score.weights(priority,2)
    np.testing.assert_equal(w[0,[3,5]],np.array([.5,.5]))
    np.testing.assert_allclose(w[1,w[1]>0],np.full(6,1/6))
    assert (score.weights(priority,3)[2]>0).sum()==2
    for k in range(5):
        codes = [sum(1<<j for j in subset) for subset in combinations(range(4),k)]
        np.testing.assert_allclose(score.weights(priority,k)[:,codes],audit294.options(priority,k))
    ids = np.zeros((2,256),dtype='u2')
    after = ids.copy()
    after[:,::64] = 1
    y = score.outcomes(ids,after,ids)
    assert (y['token'][:,0]==1).all() and (y['token'][:,15]==252/256).all()
    assert (y['lost'][:,15]==4).all() and not y['gained'].any()
    assert np.allclose(y['token']@score.weights(priority[:1],1)[0],255/256)
    cases = score.frontiers({str(x):ids+x for x in [256,128,64,32]})
    assert set(cases)==set(range(1,6))
    for cost,plans in cases.items():
        for name,x in plans.items():
            assert (x==x[:,:,:1]).all()
            assert ((64/x[:,:,0]).sum(1)==cost).all()
    np.testing.assert_equal(cases[3]['Left128'][0,:,0],np.array([128,128,64,64]))
    np.testing.assert_equal(cases[5]['Split1'][0,:,0],np.array([64,32,64,64]))
    seq = np.arange(256)*39
    msg = runner.pack14(seq)
    assert len(msg)==448 and runner.take14(msg,256)==seq.tolist()


class TestReopen(unittest.TestCase):
    def test_controls(self):
        controls()

    def test_ranking(self):
        top = np.repeat([[1.,.9,.2,.8]],64,axis=1)
        s = score.priorities(top,1-top)
        np.testing.assert_equal(np.argsort(-s[0])[0],np.array([2,3,1,0]))
        np.testing.assert_allclose(s[0],[64*np.array([0.,.1,.8,.2])])

    def test_synthetic_recount(self):
        ids,trace = fixture()
        report = json.loads(json.dumps(score.summarize(trace,ids),allow_nan=False))
        audit294.recount(report,ids,trace)
        report['starts']['Root']['budgets']['1']['policies']['Oracle']['token'] = -1
        with self.assertRaises(AssertionError):
            audit294.recount(report,ids,trace)

    def test_distinct_gain_from_error(self):
        ids = np.zeros((2,256),dtype='u2')
        root = ids.copy()
        root[:,:64] = 1
        root[:,64:96] = 1
        after = ids.copy()
        after[:,:64] = 1
        scores = np.array([[[64,32,0,0]]*2]*2)
        row = score.budget(root,after,ids,scores,1,2,{})['policies']
        assert row['Oracle']['gained']==32 and row['Probability']['gained']==0


if __name__=='__main__':
    unittest.main()
