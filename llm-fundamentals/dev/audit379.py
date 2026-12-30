"""F379. Independently rescore projected vectors, shuffled directions and votes."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval,solve

ORDERS=list(permutations(range(4)))


def verify_scores(z,matrix,rank,method,expected):
    raw=z['out'+(method if method in ('Stage','Random') else 'Link')].astype('f8')
    key=raw[:,:,68:]
    if method=='Wrong':key=np.concatenate((key[1:],key[:1]))
    t=np.zeros_like(matrix)
    for j,path in enumerate(ORDERS):
        if method!='Edge':
            for k,h in enumerate(path):t[:,j]+=raw[:,h,k]
        if method not in ('Stage','Place'):
            for a,b in zip(path,path[1:]):
                t[:,j]+=(raw[:,a,4:68]*key[:,b]).sum(1)/8.
    np.testing.assert_allclose(t,matrix,atol=1.e-11,rtol=1.e-12)
    chosen=np.asarray(ORDERS)[t.argmax(1)]
    r=np.take_along_axis(rank.astype('i8'),chosen,axis=1)
    exact=(r==np.arange(4)).all(1)
    edges=np.diff(r,axis=1)
    ahead=np.stack([r[:,j]<r[:,k] for k in range(4) for j in range(k)],axis=1)
    metrics=dict(exact=exact.mean(),either=(exact|(edges==-1).all(1)).mean(),
                 edges=(edges==1).mean(),precedence=ahead.mean(),first=(r[:,0]==0).mean(),
                 last=(r[:,-1]==3).mean(),tied=((t==t.max(1,keepdims=True)).sum(1)>1).mean())
    for k,v in metrics.items():assert abs(v-expected[k])<1.e-12
    return exact


def main(out,root):
    cfg=load(out/'setup.json')
    s=load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    for k,v in s['raw'].items():assert digest(out/(k+'.npz'))==v
    for k,v in s['training'].items():
        assert digest(out/(k+'.pt'))==v['checkpoint'] and digest(out/(k+'.npy'))==v['log']
        a=np.load(out/(k+'.npy'))
        assert a.shape==(4096,3) and np.isfinite(a).all()
        np.testing.assert_allclose(a.astype('f8').reshape(4,-1,3).mean(1),v['by_epoch'])
    with np.load(out/'inputs.npz') as z:
        st=z['starts']
        assert len(np.unique(st))==len(st)==262144
        for v in z['steps'].reshape(4,-1):
            np.testing.assert_array_equal(np.sort(v),np.arange(len(st)))
        np.testing.assert_array_equal(z['bad'],np.random.default_rng(3792).integers(24,size=len(st)))
    for name,group in s['views'].items():
        with np.load(out/(name+'.npz')) as f:d=dict(f)
        ranks=d['perm']
        assert (np.sort(ranks,axis=1)==np.arange(4)).all()
        if name in ('Gap','Contiguous','Sentence'):
            q=root/'exp_00359/001_ordering'
            with np.load(q/(name+'.npz')) as z:
                for k in z.files:np.testing.assert_array_equal(z[k],d[k])
            with np.load(q/(name+'-Split.npz')) as z:
                np.testing.assert_array_equal(z['StudentSplit'],d['edges'])
        acc=(d['full']==d['ids']).all(2).mean()
        assert acc==cfg['control'][name]['readback'] and acc>=.99
        rates,base=solve(d['edges'],ranks)
        for k,v in rates.items():assert abs(v-group['Split'][k])<1.e-12
        hit={'Split':base}
        for method,result in group.items():
            if method!='Split':
                hit[method]=verify_scores(d,d['s'+method],ranks,method,result)
        if name=='Gap':
            h=hit['Link'].astype(int)
            for k,effect in s['effects'].items():verify_interval(h-hit[k],effect)
            valid=h.mean()>=.12 and group['Link']['edges']>=.32
            yes=valid and all((h-hit[k]).mean()>=.02 for k in ('Split','Stage'))
            clear=min(m['ci95'][0] for m in s['effects'].values())>0
            assert s['decision']==('negative' if not yes else 'success' if clear else 'inconclusive')
    print('F379 paths, training logs, thresholds and aggregate scores reproduced',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
