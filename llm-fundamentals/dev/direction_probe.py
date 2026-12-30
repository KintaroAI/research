"""A masked-sibling query should change its mind when asked to look behind it."""
from functools import lru_cache
import numpy as np


def choose(delta):
    return (delta>1e-9).astype(float)+.5*(np.abs(delta)<=1e-9)


def score(pred,flip,target):
    p,f,y=(a.astype('f8').reshape(-1,4,512) for a in (pred,flip,target))
    def dot(a,b):return (a*b).sum(-1)
    original=y[:,[0,3]]
    diff=original-y[:,[2,1]]
    a=choose(dot(p[:,1:3],diff))
    b=choose(-dot(f[:,1:3],diff))
    across=np.roll(original.reshape(-1,8,2,512),-1,axis=1).reshape(-1,2,512)
    hard=choose(dot(p[:,[0,3]],y[:,[1,2]]-y[:,[3,0]]))
    local=choose(dot(y[:,1:3],diff))
    return dict(original=a,reversed=b,balanced=(a+b)/2,both=a*b,
                left=np.stack((a[:,0],b[:,1]),1),right=np.stack((a[:,1],b[:,0]),1),
                fixed=local,flips=(a==b)&(a!=.5),ties=((a==.5).astype(float)+(b==.5))*.5,
                other=choose(dot(p[:,1:3],original-across)),near=hard)


@lru_cache
def draws():
    return np.random.default_rng(3441).integers(256,size=(5000,256),dtype='i4')


def interval(values,keep):
    z=(np.asarray(values,dtype=float).mean(1)*keep).reshape(256,8).sum(1)
    n=keep.reshape(256,8).sum(1)
    boot=z[draws()].sum(1)/n[draws()].sum(1)
    return dict(estimate=float(z.sum()/n.sum()),ci95=np.quantile(boot,[.025,.975]).tolist())


def verdict(balanced,both,smallest,advantage,low):
    if balanced<.60 or both<=.2 or smallest<=.5 or advantage<=0:return 'negative'
    return 'success' if low>0 else 'inconclusive'


def report(table,keep):
    views={k:{name:interval(a,keep) for name,a in row.items()} for k,row in table.items()}
    z=table['Mixed']['balanced']
    gaps={k:interval(z-table[k]['balanced'],keep) for k in table if k!='Mixed'}
    gaps['half']=interval(z-.5,keep)
    primary=views['Mixed']
    small=min(primary[j]['estimate'] for j in ('left','right','original','reversed'))
    val=lambda f:min(f(gaps[k]) for k in ('Copy','Paired','half'))
    decision=verdict(primary['balanced']['estimate'],primary['both']['estimate'],small,
                     val(lambda g:g['estimate']),val(lambda g:g['ci95'][0]))
    return dict(views=views,gaps=gaps,decision=decision)


def controls():
    y=np.eye(512)[:32].copy()
    a=y.reshape(8,4,512)[:,[1,0,3,2]]
    b=y.reshape(8,4,512)[:,[1,2,1,2]]
    good=score(a,b,y)
    assert good['both'].all() and good['balanced'].mean()==1 and good['flips'].all()
    assert score(b,a,y)['balanced'].mean()==0 and score(a,a,y)['balanced'].mean()==.5
    tie=score(a-a,b-b,y)
    assert tie['ties'].all() and not tie['flips'].any() and tie['balanced'].mean()==.5
    x=[.6,.21,.51,.01,.01]
    assert verdict(*x)=='success'
    for i in range(len(x)):
        bad=x.copy()
        bad[i]-=.02
        assert verdict(*bad)==('negative' if i<4 else 'inconclusive')
