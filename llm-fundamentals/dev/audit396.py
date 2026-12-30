"""F396. Independently recount archives, objective histories and direct forecasts."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import solve,verify_interval


def main(out,root):
    r=load(out/'verified.json')
    cfg=load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    p=root/'exp_00373/001_scales'
    q=root/'exp_00354/001_relative'
    for name,d in [('f373',p),('f354',q)]:assert cfg[name]==digest(d/'verified.json')
    assert digest(q/'Split.npz')==load(q/'verified.json')['raw']['Split']
    original=np.load(q/'Split.npz')
    exact=(original['ids']==original['new']).all(1)
    hits={}
    levels=('ShortContiguous','LongContiguous','ShortGap','LongGap')
    for k in ('Both','Practice','Fixed'):
        assert digest(out/(k+'.npz'))==r['raw'][k]
        a=dict(np.load(out/(k+'.npz')))
        result=r['results'][k]
        for key,ref in [('oldwire','wire'),('ids','ids'),('original','new')]:
            np.testing.assert_array_equal(a[key],original[ref])
        for j in ['old','original','new']:
            right=(a['ids']==a[j])
            ok=(right.sum(1)==64)
            expected=dict(token=right.mean(),exact=ok.sum(),lost=(exact&~ok).sum(),repaired=(ok&~exact).sum())
            assert result['read'][j]==expected
        h=hits[k]={}
        for name in levels:
            path=p/('Both-'+name+'.npz')
            assert digest(path)==load(p/'verified.json')['raw']['Both-'+name]
            with np.load(path) as z:
                if k=='Both':np.testing.assert_array_equal(a[name],z['Direct' if name.startswith('Long') else 'links'])
                _,h[name]=solve(a[name],z['perm'])
                assert int(h[name].sum())==result['order'][name]
        if k=='Both':
            with np.load(p/'Both-Memory.npz') as b:
                np.testing.assert_array_equal(a['new'],b['new'])
                np.testing.assert_array_equal(a['old'],b['split'])
            continue
        m=r['training'][k]
        assert digest(out/(k+'.pt'))==m['weights'] and digest(out/(k+'.npy'))==m['log']
        y=np.load(out/(k+'.npy'))
        assert np.isfinite(y).all() and y.shape==(m['steps'],17)
        np.testing.assert_allclose(y[:,0],y[:,2]+.5*(y[:,3]+y[:,4])+.25*y[:,16],atol=1e-5)
        np.testing.assert_allclose(y[:,2],y[:,11:15].mean(1)+.5*y[:,15],atol=1e-5)
        for s,i in [(3,5),(4,8)]:
            np.testing.assert_allclose(y[:,s],.1*y[:,i]+y[:,i+1]+y[:,i+2],atol=1e-5)
        if k=='Fixed':
            assert (y[:,16]==0).all()
            np.testing.assert_array_equal(a['wire'],original['wire'])
            np.testing.assert_array_equal(a['old'],original['new'])
        else:assert (y[:,16]>0).all()
        for j in levels:
            verify_interval(h[j].astype(float)-hits['Both'][j],result['delta'][j])
        finish=m['steps']==12288
        reads=all(result['read'][j]['exact']>=1741 for j in ('new','old'))
        good=h['ShortContiguous'].sum()>=3687 and h['LongContiguous'].sum()>=3277
        ok=all(result['delta'][j]['mean']>=-.05 for j in levels[:2])
        passed=all(result['delta'][j]['ci95'][0]>-.05 for j in levels[:2])
        status='negative' if not (finish and reads and good and ok) else 'success' if passed else 'inconclusive'
        assert result['status']==status
        print(k,status,flush=True)
    for j in levels:
        verify_interval(hits['Practice'][j].astype(float)-hits['Fixed'][j],r['diff'][j])
    assert r['decision']==r['results']['Practice']['status']


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
