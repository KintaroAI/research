"""F375. Intact role prerequisites and prespecified leave-block-out sensitivity."""
import numpy as np

from binding_panel import choices,PANELS
from binding_probe import decision
from attachment_panel import WORDS,token


def readings(tok,panels,read):
    obs={}
    nouns=np.array([token(tok,' '+w) for w in WORDS])
    start=0
    for k in PANELS:
        x=panels[k].reshape(-1,8)
        y=read[start:start+len(x)]
        assert y.shape==x.shape
        target=np.repeat(nouns,len(x)//8)[:,None]
        marker=x==target
        assert (marker.sum(1)==1).all()
        ok=x==y
        obs[k+'-actors']=(int((~ok[:,int(k=='Shift')]).sum()),len(x))
        obs[k+'-nouns']=(int((~ok[marker]).sum()),len(x))
        obs[k+'-complete']=(float(ok.all(1).mean()),len(x))
        start+=len(x)
    assert start==len(read)
    return obs


def subsets(fresh,read):
    # Group the entire word x set x actor pair, including both sides and orders.
    damaged=(fresh!=read[512:2560].reshape(fresh.shape)).any((1,2))
    q,r=choices(len(fresh))
    direct=damaged[q]|damaged[r].any(1)
    group=(q//64==2*WORDS.index('crane')+1)&(q//8%8==2)
    assert (r//8==q[:,None]//8).all()
    assert direct.sum()==12 and group.sum()==16 and not (direct&~group).any()
    return dict(Block=group,Clean=~group,Direct=direct,Aligned=(q//2%2==r[:,0]//2%2))


def strata(trace,subgroups,names):
    v={}
    aligned=subgroups['Aligned']
    for title in ('Block','Clean','Direct'):
        keep=subgroups[title]
        v[title]={}
        for name in names:
            x=trace[name+'-hit']
            actor=trace[name+'-actor']
            v[title][name]=dict(n=int(keep.sum()),rate=float(x[keep].mean()),
                                actor=float(actor[keep].mean()),
                                orders=[float(x[keep&j].mean()) for j in (aligned,~aligned)])
    return v


def conclude(v,split):
    result=decision(v)
    check=decision(dict(v,Fresh=split['Clean']))['panels']['Fresh']
    if result['decision']=='success' and not check['passed']:
        result['decision']='inconclusive'
    return dict(result,clean=check)


def controls():
    arm=dict(Matched=dict(rate=.75,actor=.90,orders=[.7,.8]),
             Initial=dict(rate=.6),Displaced=dict(rate=.65))
    miss=dict(arm,Initial=dict(rate=.66))
    pair=dict(Original=arm,Fresh=arm)
    assert conclude(pair,dict(Clean=arm))['decision']=='success'
    assert conclude(pair,dict(Clean=miss))['decision']=='inconclusive'
    assert conclude(dict(pair,Fresh=miss),dict(Clean=arm))['decision']=='negative'
