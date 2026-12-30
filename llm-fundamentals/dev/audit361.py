"""F361. Independently check nearest-parent order, label permutations and comparisons."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit350 import check


def interval(x,q):
    rng=np.random.default_rng(3613)
    means=np.r_[tuple(x[rng.integers(8192,size=(50,8192),dtype=np.int32)].mean(1) for _ in range(100))]
    assert abs(q['mean']-x.mean())<1e-12
    np.testing.assert_allclose(q['ci95'],np.percentile(means,[2.5,97.5]),rtol=0,atol=1e-12)


def main(out,root):
    c=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and digest(out/'setup.json')==s['setup']
    assert all(digest(Path(__file__).with_name(k+'.py'))==v for k,v in c['code'].items())
    assert digest(root/'exp_00356/001_carriage/verified.json')==c['f356']
    assert all(digest(out/(k+'.npz'))==sha for k,sha in s['raw'].items())
    for k,r in s['training'].items():
        assert digest(out/(k+'.pt'))==r['weights'] and digest(out/(k+'-log.npy'))==r['log']
        log=np.load(out/(k+'-log.npy'))
        assert log.shape==(r['steps'],2) and np.isfinite(log).all()
        assert (log[:,1]>=0).all() and (log[:,0]>=-1e-6).all() and (log[:,0]<=2).all()
    cfg=s['training']['Shortcut']['checks']
    stop=max(cfg['1024'],cfg['2048'])<cfg['direct']-.05
    assert stop==s.get('stopped',False)
    assert s['training']['Shortcut']['steps']==(2048 if stop else 4096)
    assert s['training']['Shuffled']['steps']==4096
    order=np.random.default_rng(3501)
    perm=order.permutation(64)
    labels=np.concatenate([order.permuted(np.tile(np.arange(32)//4,(5000,1)),axis=1)
                           for _ in range(2)],axis=1)
    query=np.load(out/'query.npz')['query'].astype('d')
    query/=np.linalg.norm(query,axis=1)[:,None]
    top={}
    for name,v in s['hits'].items():
        with np.load(out/(name+'-tree.npz')) as t:
            np.testing.assert_array_equal(perm,t['order'])
            check(t,s['group'][name],labels)
        a=np.load(out/(name+'.npz'))
        keys=a['keys'].astype('d')
        keys/=np.linalg.norm(keys,axis=1)[:,None]
        pred=a['ids'].reshape(32768,10)
        for j in range(0,32768,256):
            start=j//4096*1024
            sim=query[j:j+256]@keys[start:start+1024].T
            assert np.isfinite(sim).all()
            np.testing.assert_array_equal((sim.max(1,keepdims=True)==sim).sum(1)>1,a['ties'][j:j+256])
            for i in range(10):
                ix=sim.argmax(1)
                np.testing.assert_array_equal(ix,pred[j:j+256,i])
                sim[np.arange(256),ix]=-np.inf
        wins=(pred==((np.arange(32768)//4)%1024)[:,None])
        first=wins[:,0].reshape(8192,4)
        top[name]=first.mean(1)
        assert dict(first=first.mean(),positions=first.mean(0).tolist(),
                    ties=a['ties'].sum(),ten=wins.any(1).mean())==v
    delta=top['Reopen']-top['Direct']
    interval(delta,s['opportunity'])
    ok=not stop and delta.mean()>=.05 and top['Shortcut'].mean()>=.5*(top['Reopen']+top['Direct']).mean()
    low=True
    for k in ('Direct','Shuffled'):
        x=top['Shortcut']-top[k]
        interval(x,s['gaps'][k])
        ok=ok and x.mean()>0
        low=low and s['gaps'][k]['ci95'][0]>0
    assert s['decision']==('negative' if not ok else 'success' if low else 'inconclusive')
    v=s['group']['Shortcut']
    better=all(v['purity']-s['group'][w]['purity']>=.05 for w in ('Direct','Shuffled'))
    assert s['word']==(v['purity']>=.35 and v['purity']>v['q99'] and v['hit']>=.375 and better)
    print('Verified parent choices, reads and category decisions on CPU',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
