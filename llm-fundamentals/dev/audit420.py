"""Independent CPU recount for F420 including matched schedules and paired draws."""
from pathlib import Path
import sys

import numpy as np
from audit257 import load, digest
from audit415 import read


def effect(pair,ref,record):
    rng = np.random.default_rng(4152)
    for j,(ours,other) in enumerate(zip(pair,ref)):
        delta = (ours-other)*(-1 if j else 1)
        draws = rng.choice(delta,(5000,len(delta))).mean(1)
        np.testing.assert_allclose([delta.mean(),*np.percentile(draws,[2.5,97.5])],
                                   record[j],atol=1e-12)


def audit(out,original):
    report = load(out/'verified.json')
    old = load(original/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    assert load(out/'setup.json')['f415']==digest(original/'verified.json')
    schedule = np.r_[np.arange(1,41)/40,np.ones(640),np.linspace(1.,1/120,121)[1:]]*.00005
    actual = {}
    order = None
    for arm in ('Dense','Learned','Latest','Mean'):
        result = report[arm]
        actual[arm] = read(out,arm,result)
        ref = read(original,arm,old[arm])
        effect(actual[arm],ref,report['change'+arm])
        path = out/(arm+'-train.npz')
        t = np.load(path)
        assert digest(path)==result['log']
        assert t['rows'].shape==(800,4) and len(np.unique(t['rows']))==3200
        np.testing.assert_allclose(t['rate'],schedule,atol=1e-12)
        np.testing.assert_array_equal(t['bits'],result['validation'])
        assert t['steps'].shape==(800,2) and np.isfinite(t['steps']).all()
        assert t['bits'].max()<4 and t['seconds']>0
        if order is not None:
            np.testing.assert_array_equal(order,t['rows'])
        order = t['rows']
        assert [digest(out/f'{arm}-{step}.pt') for step in (100,400,800)]==result['checkpoints']
    for other in ('Dense','Latest','Mean'):
        effect(actual['Learned'],actual[other],report['vs'+other])
    win,cost = actual['Learned']
    a,b = actual['Dense']
    kept = all((win[:128].sum()>=80,win[128:256].sum()>=80,win[256:].sum()>=128,
                10*win.sum()>=9*a.sum(),cost.mean()<=b.mean()+.02))
    (rate,_,_),(bits,lo,_) = report['changeLearned']
    outcome = 'inconclusive' if lo<=0 else 'success'
    if rate<-.01 or bits<.02:
        outcome = 'negative'
    assert (kept,outcome,outcome if kept else 'negative')==(
        report['substitute'],report['adaptation'],report['decision'])
    print('CPU checked all checkpoints, four update logs, seven contrasts and the decision.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
