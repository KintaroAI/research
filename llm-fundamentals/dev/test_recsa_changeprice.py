"""F582. No current or future prices in any decision, including the first."""
import numpy as np

from recsa_changeprice_model import features,deploy,cutoff,fit,evaluate
from recsa_alarm_score import outcome
from recsa_lookback_policy import issue

eq = np.testing.assert_array_equal


def tests():
    base = np.ones((4,128))
    r = {k:base.copy() for k in ('Local','Local32','Local512','Local96','Tree')}
    r.update(V512=np.ones((4,32)),V96=np.ones((4,32)),History_calls=np.ones((4,4),bool))
    r['V512'][0,17] += 7.
    r['Local512'][0,31] = 9.
    r['Local'][0,31] = 9.
    r['History_calls'][0,2] = False
    # A perfectly balanced pair of opposing observations yields zero slope.
    x = np.repeat([[-1.],[1.]],2,axis=0)
    y = np.tile([1.,0.],2)
    assert np.max(abs(evaluate(fit(x,y,1.-y),x)))==0.
    positive = np.array([0.,0.,1.,1.])
    model = fit(x,positive,1.-positive)
    assert model['b'][1]>0 and model['trace'][-1,1]<1.e-10
    rule = dict(b=np.r_[0.,np.ones(102)],mean=np.zeros(102),sd=np.ones(102))
    cut = dict(Detect=40.,Peak=7.,Total=36.,Suffix20=5.)
    masks,sig = deploy(r,rule,cut)
    eq(sig['Suffix20'][0,:3],[7.,8.,0.])
    eq(sig['Peak'][0,:3],[8.,9.,1.])
    for v in masks.values():
        assert not v[0,2]
    for step in range(16):
        altered = {k:v.copy() for k,v in r.items()}
        for k in ('Local','Local32','Local96','Local512'):
            altered[k].ravel()[step*32:] = 25.
        new,prices = deploy(altered,rule,cut)
        for k,v in masks.items():
            eq(prices[k][:,:step+1],sig[k][:,:step+1])
            eq(new[k][:,:step+1],v[:,:step+1])
    for use in masks.values():
        broken = r['Tree'].copy()
        broken.reshape(-1,32)[~use.ravel()] = np.nan
        clean = issue(r['Local'],r['Local96'],r['Tree'],use.reshape(-1,4))
        eq(clean,issue(r['Local'],r['Local96'],broken,use.reshape(-1,4)))
    old = np.ones(20,bool)
    four = np.arange(20)==0
    values = np.arange(20,dtype='f8')
    assert cutoff(old,four,values)==16.
    values[17:] = 16.
    assert (four|(values>cutoff(old,four,values))).sum()==1
    ci = {k:np.ones(3) for k in ('gain','specific','margin','reference','extra','intact','budget')}
    assert outcome(ci)=='success'
    for k in ci:
        assert outcome(ci|{k:[1.,-1.,2.]})=='inconclusive'
        assert outcome(ci|{k:[-1.,-1.,2.]})=='negative'
    print('Confirmed past-only alarms, slopes, withheld offers, threshold ties and outcomes.')


if __name__=='__main__':
    tests()
