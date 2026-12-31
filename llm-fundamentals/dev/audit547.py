"""F547. Independent CPU pricing, effects, and exact search reconstruction."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import load,digest
from audit524 import predict,feature_rows,replay

eq=np.testing.assert_array_equal


def unit(x):
    a=x.astype(float)
    return a/np.sqrt(np.sum(a*a,axis=-1,keepdims=True))


def rank(x,k,idx,count):
    scores=np.sum(x[:,None]*k[idx],2)
    return np.take_along_axis(idx,np.lexsort((idx,-scores),axis=1)[:,:count],1)


def exhaustive(x,k):
    s=x@k.T
    selected=[]
    for _ in range(8):
        j=s.argmax(1)
        selected.append(j)
        s[np.arange(len(x)),j]=-np.inf
    return np.stack(selected,1)


def check_bank(r,b,panel,control,source,net,prior):
    q=source['ask'][b]
    categories=source['bank'][b]
    eq(q,r['ask'])
    loc=np.full(3072,-1)
    take=np.flatnonzero(categories<3072)
    loc[categories[take]]=take
    eq(loc[q],r['truth'])
    f=np.load(panel/f'b{b}-keys.npz')
    v=unit(f['v'])
    original=f['key'].astype(float)
    z=unit(original)
    d=np.sqrt(np.sum(original**2,axis=1))
    keys=dict(Sum=original,Unit=z.astype('f2').astype(float),Exact=z,
              Displaced=(z*np.concatenate((d[24576:],d[:24576]))[:,None]).astype('f2').astype(float))
    seen=control[str(b)+'_MeanNormal_leaves']
    eq(seen,r['visits'])
    assert seen.shape==(3072,192)
    for name,k in keys.items():
        for g in np.arange(3072).reshape(-1,64):
            eq(r[name][g],rank(v[g],k,seen[g],16))
            if name in ('Sum','Exact'):
                eq(r[name+'Scan'][g],exhaustive(v[g],k))
        if name=='Exact':
            eq(r['Restricted'],rank(v,z,r['Sum'],8))
            continue
        a={i[len(name)+1:]:r[i] for i in r if i.startswith(name+'_')}
        p=r[name][:,:2]
        t=(z[p]*v[:,None]).sum(2)
        np.testing.assert_allclose(t,a['cos'],atol=2e-14)
        fm=feature_rows(dict(observed=a['price'],reference=r['reference'],cosine=t))
        weight=predict(net,np.clip((fm-prior['mean'])/prior['scale'],-8.,8.))
        np.testing.assert_allclose(weight,a['prior'],rtol=0,atol=2e-12)
        eq(r['recent'],a['views'][:,0])
        rows,slots=np.where(p==r['truth'][:,None])
        eq(a['views'][rows,slots+1],r['located'][rows])
        np.testing.assert_allclose(replay(weight,a['views']),a['cost'],atol=1e-10,rtol=0)
        print('Reconstructed',b,name,flush=True)


def stats(data,report):
    positions=sum([127,63,95,95,127,159,255,95,127,159,255])
    assert positions==report['positions'] and report['projections']==11*32
    ok=total=0
    trial,gain={},{}
    changes=np.zeros((2,3072),int)
    for r in data:
        ok+=np.count_nonzero((r['Unit'][:,:2]==r['Exact'][:,:2]).all(1))
        old,new=[np.sort(r[k][:,:2],axis=1) for k in ('Sum','Unit')]
        different=(old!=new).any(1)
        allviews=np.hstack([r[k][:,:2] for k in ('Sum','Unit','Displaced')])
        total+=int(np.sum(np.diff(np.sort(allviews,1),axis=1)!=0)+3072)
        present=r['truth']>=0
        a=r['ask'][present]
        changes[(~present).astype(int),r['ask']]=different
        for k in report['choices']:
            votes=trial.setdefault(k,np.zeros((3072,3),int))
            for j,n in enumerate((1,2,8)):
                votes[a,j]=(r[k][present,:n]==r['truth'][present,None]).any(1)
        for k in report['performance']:
            g=gain.setdefault(k,np.zeros((2,3072)))
            delta=r['reference_gain'] if k=='RareKeys' else r['recent']-r[k+'_cost']
            g[(~present).astype(int),r['ask']]=delta.mean(1)
    assert report['distinct']==total and report['agree']==ok
    eq(report['change'],changes.sum(1))
    for k,v in trial.items():
        eq(report['choices'][k],v.sum(0))
    for k,g in gain.items():
        x=report['performance'][k]
        eq(x['harmed'],(g<0).sum(1))
        eq(x['better'],(g>0).sum(1))
        np.testing.assert_allclose(x['savings'],g.mean(1))
    a,b,c=[trial[k] for k in ('Unit','Sum','Displaced')]
    u,v,w=[gain[k] for k in ('Unit','Sum','Displaced')]
    rows=dict(first=(a-b)[:,0],both=(a-b)[:,1],disturbed=(a-c)[:,0],
              present=(u-v)[0],missing=(u-v)[1],balanced=(u-v).mean(0),
              displaced=(u-w)[0],rare=(u-gain['RareKeys'])[0])
    idx=np.random.default_rng(5471).integers(0,1536,(5000,3072),dtype='i4')
    idx+=np.repeat([0,1536],1536)
    for name,x in rows.items():
        div=1 if x.dtype.kind=='i' else 3072
        val=x.sum()/div
        ci=np.percentile(x[idx].sum(1)/div,[2.5,97.5])
        np.testing.assert_allclose(report['ci'][name],[val,*ci],rtol=0,atol=1e-12)
    def decision(ns,points,bounds):
        m=[report['ci'][n] for n in ns]
        if any(i[0]<p for i,p in zip(m,points)):
            return 'negative'
        return 'inconclusive' if any(i[1]<=p for i,p in zip(m,bounds)) else 'success'
    outcomes=dict(address=decision(('first','both','disturbed'),[100,80,80],[0,0,0]),
                  prediction=decision(('present','missing','balanced','displaced'),
                                      [.003,-.001,.0015,.002],[0,-.002,0,0]),
                  quantization='success' if ok>=.99*6144 else 'negative')
    assert outcomes==report['decisions']
    assert report['decision']==min(outcomes.values(),key=['negative','inconclusive','success'].index)


def main(out,root):
    report=load(out/'scores.json')
    assert report==load(out/'verified.json') and digest(out/'setup.json')==report['setup']
    assert report['raw']==digest(out/'outputs.npz')
    file=np.load(out/'outputs.npz')
    source=root/'exp_00478/001_lexbank'
    bank=dict(np.load(source/'sources.npz'))
    control=np.load(root/'exp_00540/001_canopy/outputs.npz')
    path=root/'exp_00524/001_utility'
    prior=np.load(path/'training.npz')
    original=np.load(path/'478-reads.npz')
    net={k:v.numpy() for k,v in torch.load(path/'Utility.pt',map_location='cpu',weights_only=True).items()}
    rows=[]
    for b in (0,1):
        r={k[2:]:file[k] for k in file if k.startswith(str(b)+'_')}
        eq(original['Utility'][b*3072:(b+1)*3072],r['reference_gain'])
        eq(original['read'][b*3072:(b+1)*3072,0],r['recent'])
        check_bank(r,b,source,control,bank,net,prior)
        rows.append(r)
    stats(rows,report)
    print('F547 CPU audit verified all keys and scans, priors, forecasts, costs and decisions.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
