"""F403. Recount three generations and solve the four ordering panels on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import solve,verify_interval

eq=np.testing.assert_array_equal


def check(d,s):
    rng=np.random.default_rng(4033)
    g=np.concatenate([d[rng.integers(2048,size=(50,2048))].sum(1) for _ in range(100)])
    eq(d.sum()/2048,s['mean'])
    np.testing.assert_allclose(np.percentile(g,[2.5,97.5])/2048,s['ci95'],atol=1e-14,rtol=0)


def main(out,root):
    r=load(out/'verified.json')
    cfg=load(out/'setup.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    p=root/'exp_00373/001_scales'
    q=root/'exp_00396/001_stableforecast'
    for name,d in [('f373',p),('f396',q)]:assert cfg[name]==digest(d/'verified.json')
    assert digest(q/'Practice.npz')==load(q/'verified.json')['raw']['Practice']
    stored=dict(np.load(q/'Practice.npz'))
    bits,orders={},{}
    levels=('ShortContiguous','LongContiguous','ShortGap','LongGap')
    files=('old','middle','new')
    for k in ('Latest','First'):
        assert digest(out/(k+'.npz'))==r['raw'][k]
        a=dict(np.load(out/(k+'.npz')))
        s=r['results'][k]
        eq(stored['ids'],a['ids'])
        eq(stored['oldwire'],a['oldwire'])
        eq(stored['wire'],a['middlewire'])
        assert a['ids'].shape==(2048,64)
        table=bits[k]={}
        for tag in files:
            ref=stored['old' if tag=='old' else 'new']
            was=(ref==a['ids']).sum(1)==64
            right=a[tag]==a['ids']
            ok=table[tag]=right.sum(1)==64
            v=s['read'][tag]
            assert int(ok.sum())==v['exact'] and right.mean()==v['token']
            assert v['lost']==int(was.sum()-(ok&was).sum())
            assert v['repaired']==int(ok.sum()-(ok&was).sum())
            check(ok.astype(int)-was,v['delta'])
        h=orders[k]={}
        for name in levels:
            path=p/('Both-'+name+'.npz')
            assert digest(path)==load(p/'verified.json')['raw']['Both-'+name]
            with np.load(path) as z:
                _,h[name]=solve(a[name],z['perm'])
                _,ref=solve(stored[name],z['perm'])
            assert int(h[name].sum())==s['order'][name]
            verify_interval(h[name].astype(float)-ref,s['delta'][name])
        info=r['training'][k]
        assert digest(out/(k+'.pt'))==info['weights'] and digest(out/(k+'.npy'))==info['log']
        y=np.load(out/(k+'.npy'))
        assert np.isfinite(y).all() and y.shape==(info['steps'],17)
        assert (y[:,16]>0).all()
        np.testing.assert_allclose(y[:,0],y[:,2]+.5*(y[:,3]+y[:,4])+.25*y[:,16],atol=1e-5)
        np.testing.assert_allclose(y[:,2],y[:,11:15].mean(1)+.5*y[:,15],atol=1e-5)
        for b,i in [(3,5),(4,8)]:
            np.testing.assert_allclose(y[:,b],.1*y[:,i]+y[:,i+1]+y[:,i+2],atol=1e-5)
        deltas=[s['read'][j]['delta'] for j in files[:2]]+[s['delta'][j] for j in levels[:2]]
        ok=info['steps']==12288 and min(v.sum() for v in table.values())>=1741
        ok=ok and h[levels[0]].sum()>=3687 and h[levels[1]].sum()>=3277
        ok=ok and all(v['mean']>=-.05 for v in deltas)
        passed=all(v['ci95'][0]>-.05 for v in deltas)
        assert s['status']==('negative' if not ok else 'success' if passed else 'inconclusive')
        print(k,s['status'],flush=True)
    assert r['training']['Latest']['source']!=r['training']['First']['source']
    for t in files:check(bits['Latest'][t].astype(int)-bits['First'][t],r['diff'][t])
    for t in levels:verify_interval(orders['Latest'][t].astype(float)-orders['First'][t],r['diff'][t])
    assert r['decision']==r['results']['Latest']['status']


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
