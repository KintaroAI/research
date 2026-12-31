"""F546. Check the one-record prior, exact work ledger, intervals and thresholds."""
import unittest

import numpy as np

import recsa_sharedprice_read as read
import recsa_sharedprice_stats as stats
import recsa_utility_model as utility


def checks():
    x = np.array([-1.,0.,2.])
    exp = np.exp(x)
    mass = .75*exp/(1+2*exp)
    prior = np.column_stack([1-2*mass,mass,mass])
    w = read.one(prior,np.array([1,0,1]))
    np.testing.assert_allclose(w[:,1:].sum(1),.75*exp/(1+exp))
    np.testing.assert_allclose(w.sum(1),1.)
    assert w[0,1] == w[1,2] == w[2,1] == 0.
    cost = np.repeat(np.array([[2.,1.,1.]]),32).reshape(1,3,32)
    fake = {'Shared':dict(read=cost,w=prior[:1]),'Tail':dict(w=w[:1])}
    tests = read.controls(fake)
    np.testing.assert_array_equal(tests['Exchange'],utility.issued(prior[:1],cost))
    total = tests['TailPrior'].sum()
    np.testing.assert_allclose(total,-np.log2(w[0] @ np.exp2(-cost.sum(2)[0])))
    assert read.WORK['Shared'] == (127+255*2,3*32+2*96+64)
    assert read.WORK['Quick'] == (127+255*2+95+159*2,352)
    assert read.WORK['Three'] == (127+255*2+63+95+2*(159+127),352)
    assert read.WORK['Two'] == (read.WORK['Three'][0]-255,320)
    assert read.WORK['Tail'] == (127+2*191,352)
    assert read.WORK['Cosine'] == (127+255,64+96+32*2)
    assert read.WORK['Recent'] == read.WORK['Pointer'] == (127,32)
    toy = stats.bootstrap(np.array([0,0,1,1]),dict(k=np.array([0.,0.,2.,2.])))
    assert toy['k'] == [1.,1.,1.]
    a = dict(balanced=.95,present=dict(saved=.95))
    arms = dict(Shared=a,Three=dict(balanced=1.,present=dict(saved=1.)))
    diff = {k:[.1,.05] for k in ('vs_Exchange','balanced90','present90')}
    diff.update(extra=[.001,0.,.0015],harm=[.02])
    times = dict(Shared=dict(reader=dict(ratio=.85),total=dict(ratio=.99)))
    assert stats.decision(arms,diff,times)['decision'] == 'success'
    diff['extra'][2]=.002
    assert stats.decision(arms,diff,times)['decision'] == 'inconclusive'
    times['Shared']['total']['ratio']=1.
    assert stats.decision(arms,diff,times)['decision'] == 'negative'


class Controls(unittest.TestCase):
    def test_ledger(self):
        checks()


if __name__ == '__main__':
    unittest.main()
