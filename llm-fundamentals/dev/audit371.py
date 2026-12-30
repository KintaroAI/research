"""Independent F371 panel, path, paired difference and qualification checks."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit359 import solve,verify_interval


def main(out,root):
    cfg,s=load(out/'setup.json'),load(out/'scores.json')
    assert s==load(out/'verified.json') and digest(out/'setup.json')==s['setup']
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    q=root/'exp_00359/001_ordering'
    assert digest(q/'verified.json')==cfg['f359']
    z=np.load(root/'exp_00348/001_gap/panel.npz')
    w=z['windows'][z['arrival'][128:].reshape(-1)]
    for name,step in [('Contiguous',32),('Gap',48)]:
        p=s['panels'][name]
        assert digest(out/(name+'.npz'))==s['raw'][name]
        a=np.load(out/(name+'.npz'))
        perm=np.load(q/(name+'.npz'))['perm'].astype(int)
        seq=np.stack([w[:,32+i*step:64+i*step] for i in range(4)],1)
        ids=seq[np.arange(len(perm))[:,None],perm]
        np.testing.assert_array_equal(perm,a['perm'])
        np.testing.assert_array_equal(ids,a['ids'])
        ok=ids==a['read']
        valid=ok.all(2).all(1)
        assert p['recovery']==dict(token=ok.mean(),pieces=ok.all(2).mean(),intact=valid.sum())
        hit={}
        for k in ('Original','Direct','Reopen','Reencode','Displaced'):
            rates,hit[k]=solve(a[k],perm)
            x=p['methods'][k]
            assert hit[k].sum()==x['count'] and hit[k][valid].sum()==x['intact']
            for j,b in rates.items():assert abs(b-x['rates'][j])<1e-12
        for k in ('Reopen','Reencode'):
            t=p['tests'][k]
            before=hit[k].astype(float)-hit['Original']
            margin=hit[k].astype(float)-hit['Direct']
            verify_interval(before,t['original'])
            verify_interval(margin,t['direct'])
            ready=hit['Original'].mean()>=.4 and ok.all(2).mean()>=.9
            ready=ready and hit['Original'].mean()-hit['Displaced'].mean()>=.20
            result='inconclusive'
            if ready:
                if before.mean()<-.05 or margin.mean()<.10:result='negative'
                elif t['original']['ci95'][0]>-.05 and t['direct']['ci95'][0]>0:result='success'
            assert result==t['decision']
            if name=='Contiguous':assert s['decision' if k=='Reopen' else 'second']==result
        print('Confirmed',name,'recovery and all orderings')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
