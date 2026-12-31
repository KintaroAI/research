"""F572. Does the passage reader add anything to a literal continuation cache?"""
import numpy as np
from recsa_phase_score import crop
from recsa_echo_index import recall,estimate

LIMITS=dict(gain=.02,specific=.02,intact=-.005,removed=-.005)
ARMS=('Local','History','Copy','Both','Near','StrongCopy','StrongBoth')


def strong(base,votes):
    """Independent per-stream likelihood filters, with .5 prior mass on zero."""
    options=np.array([0.,1/1024,1/128,1/16,.25,.5])
    bank=np.full((len(base),4,6),.1)
    bank[:,:,0]=.5
    result=base.copy()
    for j in range(base.shape[1]):
        length,n,hit=votes[:,j,:3].T
        rows=np.flatnonzero(n)
        band=np.searchsorted([3,4,8],length[rows],side='right')
        prior=bank[rows,band]
        ratio=hit[rows]/n[rows]*np.exp2(base[rows,j])
        updated=prior*(1+(ratio-1)[:,None]*options)
        evidence=updated.sum(1)
        result[rows,j]-=np.log2(evidence)
        bank[rows,band]=updated/evidence[:,None]
    assert np.cumsum(result-base,1).max()<=4+1.e-8
    return result


def apply(lib,words,starts,local,history):
    """The padded ID cannot occur within a matching query."""
    assert words.dtype==np.uint16 and words.max()<10000
    pad=530
    x=np.pad(words,((0,0),(pad,0)),constant_values=65535)
    raw=dict(Local=local,History=history)
    for h,label in [(16384,'Full'),(512,'Small')]:
        votes=np.stack([recall(lib,row,int(t)+pad,local.shape[1],h)
                        for row,t in zip(x,starts)])
        raw[label]=votes
        for name,b in ([('Near',local)] if h==512 else [('Copy',local),('Both',history)]):
            raw[name]=np.stack([estimate(lib,y,e)[0] for y,e in zip(b,votes)])
            if h==16384:
                raw['Strong'+name]=strong(b,votes)
    return raw


def verdict(ci,limits):
    if any(ci[k][0]<v for k,v in limits.items()):
        return 'negative'
    if any(ci[k][1]<(v if v<0 else 0) or (v>0 and ci[k][1]==0)
           for k,v in limits.items()):
        return 'inconclusive'
    return 'success'


def describe(r,end):
    x={k:crop(r[k],end-128) for k in ARMS}
    v=r['Full']
    match=crop(v[:,:,0],end-128)>0
    support=crop(v[:,:,2],end-128)>0
    groups={}
    gain=x['Local']-x['History']
    for key,mask in [('absent',~match),('miss',match&~support),('hit',support)]:
        groups[key]=dict(n=int(mask.sum()),per_id=float(gain[mask].sum()/gain.size),
                         average=float(gain[mask].mean()) if mask.any() else None)
    table=dict(ending={k:float(y.mean()) for k,y in x.items()},
               stream={k:float(r[k].mean()) for k in ARMS},groups=groups)
    return table,{k:y.mean(1) for k,y in x.items()}


def measures(rows):
    a,b,c=[rows[t] for t in ('Interrupted','Removed','Intact')]
    gain=a['Copy']-a['Both']
    removed=b['Copy']-b['Both']
    d=dict(gain=gain,specific=gain-removed,removed=removed,intact=c['Copy']-c['Both'],
           strong=a['StrongCopy']-a['StrongBoth'],echo=a['History']-a['Both'],
           long=a['Near']-a['Copy'],raw=a['Local']-a['Copy'],original=a['Local']-a['History'])
    n=len(gain)
    rng=np.random.default_rng(5721)
    idx=rng.integers(n,size=(5000,n),dtype='i4')
    ci={k:[float(y.mean()),*np.percentile(y[idx].mean(1),[2.5,97.5]).tolist()] for k,y in d.items()}
    return dict(ci=ci,decision=verdict(ci,LIMITS),extra=verdict(ci,dict(echo=.001)))
