"""F392. Keep the mixture and archived selection fixed while replacing the words."""
import numpy as np
from hedge_probe import mix

METHODS=('Tree','Rare','Swap','Fill','Rotate')
POLICIES=('Soft','Half','Hard')


def donors(query,banks,selected,keep):
    n=query.shape[1]
    rng=np.random.default_rng(3921)
    displaced=np.full_like(selected,-1)
    for j in range(2):
        for allowed in [False,True]:
            ix=np.flatnonzero(keep[n*j:n*(j+1)]==allowed)+n*j
            for _ in range(10000):
                chosen=rng.permutation(selected[ix])
                if (chosen!=selected[ix]).all() and (chosen!=query.ravel()[ix]).all():
                    displaced[ix]=chosen
                    break
            else:raise ValueError('Unable to displace this set of winners')
            np.testing.assert_array_equal(np.sort(displaced[ix]),np.sort(selected[ix]))
    shared=np.intersect1d(*banks)
    assert (shared>=n).all() and len(shared)>=n
    random=np.random.default_rng(3922).choice(shared,n,replace=False)
    fill=random[query.ravel()]
    assert (displaced>=0).all() and (fill!=query.ravel()).all()
    return displaced,fill


def decision(x,y,t):
    if x['mean']<t or y['mean']<t:return 'negative'
    return 'success' if min(x['ci'][0],y['ci'][0])>0 else 'inconclusive'


def rare(present,missing):
    if present['mean']<=0 or missing['mean']<-.001:return 'negative'
    return 'success' if present['ci'][0]>0 and missing['ci'][0]>-.001 else 'inconclusive'


def intervals(x):
    keys=list(x)
    rng=np.random.default_rng(3923)
    v=np.column_stack([x[k] for k in keys])
    y=np.concatenate([v[rng.integers(len(v),size=(40,len(v)))].mean(1) for i in range(125)])
    return {k:dict(mean=float(x[k].mean()),ci=np.quantile(y[:,i],[.025,.975]).tolist())
            for i,k in enumerate(keys)}


def measure(a):
    methods={}
    comparison={}
    u=a['suffix']
    delta={}
    for name in METHODS:
        accepted=a['literal' if name=='Rare' else 'accepted']
        for rule in POLICIES:
            v,_=mix(u,a[name],accepted,rule)
            key=name+rule
            delta[key]=z=(u-v).mean(1)
            row=methods[key]={}
            for tag in ['present','missing']:
                ix=a[tag]
                row[tag]=dict(saved=float(z[ix].mean()),opened=int(accepted[ix].sum()),
                              accept=float((z[ix]*accepted[ix]).mean()),
                              decline=float((z[ix]*~accepted[ix]).mean()))
                if rule=='Soft' and name!='Tree':
                    comparison[name+tag]=delta['TreeSoft'][ix]-z[ix]
    gaps=intervals(comparison)
    present=decision(gaps['Swappresent'],gaps['Fillpresent'],.005)
    missing=decision(gaps['Swapmissing'],gaps['Fillmissing'],.0005)
    lexical=rare(gaps['Rarepresent'],gaps['Raremissing'])
    return dict(methods=methods,contrasts=gaps,decision=present,missing=missing,lexical=lexical)


def tests():
    def score(x,y):return dict(mean=x,ci=[y,x+.02])
    a,b,c=score(.005,.001),score(.006,0),score(.003,.002)
    assert decision(a,a,.005)=='success' and decision(a,b,.005)=='inconclusive'
    assert decision(c,a,.005)=='negative'
    assert rare(a,score(-.0001,-.0003))=='success'
    assert rare(b,a)=='inconclusive' and rare(a,score(-.002,-.003))=='negative'
    q=np.tile(np.arange(24),(2,1))
    banks=np.array([np.r_[np.arange(i,i+12),np.arange(24,48)] for i in (0,12)])
    addr=np.tile(np.arange(24,48),2)
    accepted=np.tile([True,False],24)
    x,y=donors(q,banks,addr,accepted)
    assert (x!=addr).all() and np.array_equal(y[:24],y[24:])
