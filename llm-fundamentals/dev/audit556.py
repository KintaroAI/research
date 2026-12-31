"""F556. Recover sequential losses from joint path probabilities and verify all decisions."""
from pathlib import Path
import sys

import numpy as np
from audit257 import load,digest


def check(a,b,p,n,save,k):
    left,right=[-x.reshape(-1,n).cumsum(1)+np.log2(w) for x,w in ((a,1-p),(b,p))]
    score=np.logaddexp2(left,right)
    prev=np.exp2(right-score)
    weights=np.column_stack((np.full(len(prev),p),prev[:,:-1])).reshape(a.shape)
    issued=-np.diff(score,axis=1,prepend=0.).reshape(a.shape)
    np.testing.assert_allclose(issued,save[k],rtol=0,atol=1e-10)
    np.testing.assert_allclose(weights,save[k+'_w'],rtol=0,atol=1e-10)
    for x,w in ((a,1-p),(b,p)):
        assert (issued-x).reshape(-1,n).sum(1).max()<=-np.log2(w)+1e-10


def main(out,root):
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    losses={}
    for tag,sha in r['files'].items():
        assert sha==digest(out/(tag+'.npz'))
        base=np.load(root/'exp_00554/001_reconnect'/(tag+'.npz'))
        m=dict(np.load(out/(tag+'.npz')))
        check(base['Local512'],base['Local96'],.25,128,m,'Local')
        check(base['Local96'],base['Tree'],.5,32,m,'Read')
        for k,p in [('Nested',.25),('Smaller',.125),('Flat',.25)]:
            check(m['Local'],base['Tree'] if k=='Flat' else m['Read'],p,128,m,k)
        for k,view in [('Far','Far'),('Adjacent','Adjacent'),('Carry','Tree'),('Short','Local32')]:
            check(base['Local96'],base[view],.5,128 if k=='Carry' else 32,m,k+'Inner')
            check(m['Local'],m[k+'Inner'],.25,128,m,k)
        dep=r['summary'][tag]
        for name,cost in dep['cost'].items():
            np.testing.assert_allclose(cost,m[name].mean(),rtol=0,atol=1e-12)
        change=m['Nested']-m['Local']
        np.testing.assert_allclose([dep['worst'],dep['peak']],[change.sum(1).max(),change.max()])
        assert dep['harmed']==int((change.sum(1)>0).sum())
        losses[tag]={k:v.mean(1) for k,v in m.items()}
        losses[tag]['full']=base['Local512'].mean(1)
    x,y,z=(losses[k] for k in ['Interrupted','Removed','Intact'])
    d={k:x[n]-x['Nested'] for k,n in [('gain','Local'),('far','Far'),('adjacent','Adjacent'),
                                         ('short','Short'),('refresh','Carry')]}
    d.update(removed=y['Local']-y['Nested'],intact=z['Local']-z['Nested'],safety=z['full']-z['Nested'])
    d['specific']=d['gain']-d['removed']
    rng=np.random.default_rng(5561)
    idx=rng.integers(2048,size=(5000,2048),dtype='i4')
    for k,v in d.items():
        l,h=np.percentile(v[idx].mean(1),[2.5,97.5])
        np.testing.assert_allclose(r['ci'][k],[v.mean(),l,h],atol=1e-12)
    for label,tests in [('refresh',{'refresh':.005}),('safety',{'safety':-.005}),
                         ('decision',dict(gain=.02,far=.01,adjacent=.01,specific=.01,removed=-.005,intact=-.005))]:
        ok=limit=True
        for k,floor in tests.items():
            ok &= d[k].mean()>=floor
            bound=r['ci'][k][1]
            limit &= bound>0 if floor>0 else bound>=floor
        assert r[label]==('negative' if not ok else 'success' if limit else 'inconclusive')
    assert r['inputs']==4*(512+96+160+3*31) and r['projections']==128*3
    print('F556 verified full posterior paths, both-expert bounds, decisions and paired estimates.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
