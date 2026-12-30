"""Labels and full-scan targets are used only after collecting query traces."""
import numpy as np
from breadth_probe import interval


def membership(sim):
    seen=np.isfinite(sim)
    assert not np.isnan(sim).any()
    if sim.shape[1]<10:return seen.astype(float)
    threshold=np.partition(sim,-10,axis=1)[:,-10,None]
    cut=np.where(np.isfinite(threshold),threshold,-1e10)
    over=sim>cut+1e-9
    tie=np.abs(sim-cut)<=1e-9
    need=(np.minimum(seen.sum(1),10)-over.sum(1))[:,None]
    assert (need>=0).all() and (tie.sum(1,keepdims=True)>=need).all()
    return over+tie*(need/np.maximum(1,tie.sum(1,keepdims=True)))


def score(sim,ids,source,query,ideal=None):
    got=source[ids]
    keep=query[:,None]!=got
    rel=query[:,None]//4==got//4
    fraction=membership(np.where(keep,sim,-np.inf))
    precision=(fraction*rel).sum(1)/10
    if ideal is None:
        assert sim.shape==(384,384)
        return fraction,precision
    target=np.take_along_axis(ideal,ids,axis=1)
    overlap=np.minimum(target,fraction).sum(1)/10
    return np.stack([overlap,precision],axis=1)


def summary(rows):
    def view(y):return dict(**interval(y.reshape(48,16)),groups=y.reshape(-1,8).mean(0).tolist())
    return dict(recall=view(rows[:,0]),precision=view(rows[:,1]))


def decision(local,flat):
    g=local['Grouped']
    chance=36/372
    gaps=dict(half=g[:,0]-.5,gain=g[:,1]-(chance+.85*(flat-chance)))
    for k in ('Order','Miswired','SameCost'):gaps[k]=g[:,0]-local[k][:,0]
    stats={k:interval(x.reshape(48,16)) for k,x in gaps.items()}
    borders={'half','gain'}
    def passed(f):return all(f(v)>=-1e-12 if k in borders else f(v)>0 for k,v in stats.items())
    verdict='negative' if not passed(lambda v:v['estimate']) else (
        'success' if passed(lambda v:v['ci95'][0]) else 'inconclusive')
    return dict(decision=verdict,gaps=stats)


def controls():
    x=np.zeros((1,12))
    np.testing.assert_allclose(membership(x),10/12)
    x[0,:2]=1
    np.testing.assert_allclose(membership(x)[0,2:],.8)
    assert membership(np.full((2,11),-np.inf)).sum()==0
    assert membership(np.array([[0,-np.inf,-np.inf]])).sum()==1
