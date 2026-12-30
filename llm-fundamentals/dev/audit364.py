"""F364. Independently check nearest-parent order, label permutations and comparisons."""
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
    assert digest(root/'exp_00361/001_shortcut/verified.json')==c['f361']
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
    t=dict(np.load(out/'trace.npz'))
    a=np.load(root/'exp_00348/001_gap/panel.npz')
    np.testing.assert_array_equal(t['ids'],a['windows'][a['arrival'][128:].flatten(),:64])
    intact=(t['ids']==t['read']).all(1)
    ok=(t['ids']==t['read']).reshape(-1,16).all(1)
    assert s['report']==dict(records=len(intact),token=(t['ids']==t['read']).mean(),
                              piece=ok.mean(),intact=intact.sum())
    for tag,results in s['similarity'].items():
        x=t[tag+'Original'].astype('d')
        for j,z in results.items():
            y=t[tag+j].astype('d')
            if j=='Donor':np.testing.assert_array_equal(y,np.roll(x,-4,0))
            if j=='Reencode':np.testing.assert_array_equal(x[ok],y[ok])
            v=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
            assert abs(v.mean()-z['mean'])<1e-10 and abs(v[ok].mean()-z['intact'])<1e-10
            if not ok.all():assert abs(v[~ok].mean()-z['damaged'])<1e-10
    top={}
    for name,v in s['hits'].items():
        with np.load(out/(name+'-tree.npz')) as z:
            np.testing.assert_array_equal(perm,z['order'])
            check(z,s['group'][name],labels)
        a=dict(np.load(out/(name+'.npz')))
        if name in ('Original','Reencode','Reopen'):
            x=t['Key'+name].reshape(8192,4,128).mean(1,dtype='f8')
            np.testing.assert_array_equal(a['keys'],x)
        for target,ties in [('ids','ties'),('centered','dead')]:
            offset=0 if target=='ids' else t['center']
            query=t['query'].astype('d')-offset
            keys=a['keys'].astype('d')-offset
            query/=np.linalg.norm(query,axis=1)[:,None]
            keys/=np.linalg.norm(keys,axis=1)[:,None]
            pred=a[target].reshape(32768,10)
            for j in range(0,32768,256):
                start=j//4096*1024
                sim=query[j:j+256]@keys[start:start+1024].T
                assert np.isfinite(sim).all()
                np.testing.assert_array_equal((sim.max(1,keepdims=True)==sim).sum(1)>1,a[ties][j:j+256])
                for i in range(10):
                    ix=sim.argmax(1)
                    np.testing.assert_array_equal(ix,pred[j:j+256,i])
                    sim[np.arange(256),ix]=-np.inf
            wins=(pred==((np.arange(32768)//4)%1024)[:,None])
            first=wins[:,0].reshape(8192,4)
            ref=v if target=='ids' else v['centered']
            assert first.mean()==ref['first'] and wins.any(1).mean()==ref['ten']
            assert a[ties].sum()==ref['ties'] and ref['positions']==first.mean(0).tolist()
            if target=='ids':
                top[name]=first.mean(1)
                for j,mask in [('intact',intact),('damaged',~intact)]:
                    assert v['subsets'][j]==dict(hits=first[mask].sum(),n=mask.sum())
    gap=top['Original']-top['Reopen']
    interval(gap,s['gap'])
    assert intact.sum()>=1024 and gap.mean()>0
    for kind,k,prop,other in [('primary','Reencode',.8,['Reopen']),('secondary','Source',.5,['Wrong','Shortcut'])]:
        info=s[kind]
        x=top[k]-top['Reopen']
        interval(x,info['improvement'])
        yes=x.mean()>=prop*gap.mean() and not (kind=='secondary' and stop)
        support=True
        for j in other:
            contrast=info['differences'][j]
            interval(top[k]-top[j],contrast)
            yes=yes and contrast['mean']>0
            support=support and contrast['ci95'][0]>0
        assert info['decision']==('negative' if not yes else 'success' if support else 'inconclusive')
    assert s['decision']==s['primary']['decision']
    print('Verified both searches, subset scores and similarity decisions.',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
