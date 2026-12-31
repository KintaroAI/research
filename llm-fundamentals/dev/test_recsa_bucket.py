"""F587. Causal budget boundary cases and signed criteria."""
import numpy as np
import recsa_bucket_policy as policy


def budget():
    yes = np.ones((4,16),dtype=bool)
    eq = np.testing.assert_array_equal
    active = np.zeros_like(yes)
    active[2:] = True
    issued = policy.apply(yes,active)
    eq(np.flatnonzero(issued['Blind']),np.arange(3,64,4))
    eq(np.flatnonzero(issued['Single']),np.arange(32,64,4))
    eq(np.flatnonzero(issued['Bucket']),np.r_[32:42,44:64:4])
    assert not issued['Bucket'][0].any()
    eq(issued['Detect'],active)
    single = np.zeros_like(yes)
    single.ravel()[[0,7,15,16]] = True
    for value in policy.apply(single,single).values():
        assert value[1,0]
    sparse = policy.apply(single,single)
    eq(np.flatnonzero(sparse['Bucket']),[16])
    assert policy.prefix(sparse['Bucket'][None],single[None])
    assert not policy.prefix(sparse['Detect'][None],single[None])
    for j in (0,3,17,40,62):
        changed = yes.copy()
        changed.ravel()[j+1:] = False
        alt = policy.apply(changed,changed&active)
        for k in issued:
            eq(alt[k].ravel()[:j+1],issued[k].ravel()[:j+1])
    for cap in (1,8):
        eq(policy.limited(yes,yes,cap),issued['Blind'])
        assert not policy.limited(yes,~yes,cap).any()
    return 11


def criteria():
    n = 128
    x = np.full(n,.125)
    c = policy.intervals(x,.5*x,.5*x)
    assert c['specific']==[.0625]*3
    assert policy.decision(c,True)=='success'
    assert policy.decision(c,False)=='negative'
    assert policy.decision(c|dict(margin=[-.001,-.002]),True)=='negative'
    assert policy.decision(c|dict(gain=[.0049,.001]),True)=='negative'
    assert policy.decision(c|dict(reference=[.001,0]),True)=='inconclusive'
    assert policy.decision(c|dict(specific=[.005,.0001],margin=[0,0]),True)=='success'
    assert policy.decision(c|dict(specific=[.005,.0001],margin=[0,-.001]),True)=='inconclusive'
    return 7


if __name__=='__main__':
    print('F587',budget(),'budget cases and',criteria(),'threshold cases passed')
