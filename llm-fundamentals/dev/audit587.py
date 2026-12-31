"""F587. Independent permission-index accounting, odds, and paired block audit."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit569 import near,eq
from audit574 import joint,posterior,TRIPLE

N=2304
ARMS=('Bucket','Single','Blind','Detect')


def recover(allow,request,arm):
    # Count permissions only at successive requests, using their ranks.
    rank=allow.ravel().cumsum()
    assert not np.any(request & ~allow)
    if arm=='Detect':
        return request
    if arm=='Blind':
        return allow & (rank.reshape(allow.shape)%4==0)
    indices=np.flatnonzero(request)
    limit={'Single':1,'Bucket':8}[arm]
    last=0
    spare=0.
    out=np.zeros(allow.size,bool)
    for i in indices:
        spare=min(limit,spare+(rank[i]-last)/4)
        last=rank[i]
        if spare>=1:
            out[i]=True
            spare-=1
    return out.reshape(allow.shape)


def pricing(f,calls):
    raw=f['Local']
    prop=joint(f['Local96'],f['Tree'],.5,32)[0]
    choices=np.where(calls.reshape(-1,4).repeat(32,axis=1),prop,raw)
    price=joint(raw,choices,.125,128)[0].reshape(-1,512)
    return joint(f['Anchor'],posterior(price,f['FullVotes']),.05,512)[0]


def span(z,f):
    return np.stack([row[j:j+128] for row,j in zip(z,f['phase'],strict=True)])


def grade(pairs,doc,prefix):
    a,b=pairs
    truth=a[1]-b[1]
    values=dict(gain=a[0],removed=b[0],specific=a[0]-b[0],reference=truth,
                margin=a[0]-b[0]-.8*truth)
    rng=np.random.default_rng(5792)
    draws=rng.integers(N,size=(5000,N//64),dtype='i4')
    ci={}
    for k,v in values.items():
        grouped=np.mean([np.roll(v,-offset) for offset in range(64)],axis=0)
        ci[k]=[v.mean(),*np.quantile(grouped[draws].mean(1),[.025,.975])]
        near(ci[k],doc['ci'][k],1.e-10)
    point=(prefix and ci['gain'][0]>=.005 and ci['specific'][0]>=.005
           and ci['reference'][0]>0 and ci['margin'][0]>=0)
    lower=min(ci[k][1] for k in ('gain','specific','reference'))>0 and ci['margin'][1]>=0
    assert doc['decision']==('negative' if not point else 'success' if lower else 'inconclusive')


def inspect(raw,doc,p,arm,inputs):
    a,b,c=inputs
    seen=raw[arm+'Calls']
    assert seen.shape==(p,N,16) and seen.dtype==np.bool_
    for key in ('OriginalCalls','DetectCalls'):
        eq(a[key],b[key])
    issued=np.zeros((N,16),bool)
    prefix=True
    available=0
    for j in range(p):
        def mixed(k):
            v=c[k].copy()
            v[j::p]=a[k][j::p]
            return v
        allow=mixed('OriginalCalls')
        use=recover(allow,mixed('DetectCalls'),arm)
        eq(use,seen[j])
        prefix=prefix and bool(np.all(4*use.cumsum()<=allow.cumsum()))
        issued[j::p]=use[j::p]
        available+=int(allow.sum())
    assert doc['calls']==seen.sum() and doc['available']==available
    assert doc['returns']==issued.sum() and doc['prefix']==prefix
    if arm!='Detect':
        assert prefix
    pairs=[]
    for k,f in zip(TRIPLE[:2],(a,b),strict=True):
        actual=raw[arm+k]
        assert actual.shape==(N,128)
        near(actual,span(pricing(f,issued),f),1.e-9)
        if arm=='Detect':
            near(actual,span(f['Detect'],f),1.e-9)
        local=span(f['Never'],f)
        base=span(f['Original'],f)
        pairs.append(((local-actual).mean(1),(local-base).mean(1)))
    grade(pairs,doc,prefix)


def main(out,root):
    doc=load(out/'verified.json')
    assert doc['setup']==digest(out/'setup.json') and doc==load(out/'scores.json')
    src=root/'exp_00584/001_transfergate'
    data=load(src/'verified.json')
    assert data==load(src/'scores.json') and data['setup']==digest(src/'setup.json')
    inputs=[]
    for k in TRIPLE:
        path=src/(k+'.npz')
        assert digest(path)==data['files'][k]
        with np.load(path) as f:
            inputs.append(dict(f))
    for period in (16,2,1):
        key=str(period)
        path=out/('p'+key+'.npz')
        assert doc['files'][key]==digest(path)
        with np.load(path) as f:
            for arm in ARMS:
                inspect(f,doc['cases'][key][arm],period,arm,inputs)
        print('Verified every budget prefix, paired costs, intervals and decisions at period',key,flush=True)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:3]))
