"""F377. Score assignment reversal and name placement independently."""
import numpy as np
from handoff377_panel import VERBS

TOL=1e-9


def score(x,d):
    z=x.astype(float)
    norm=np.linalg.norm(z,axis=1,keepdims=True)
    assert (norm>0).all() and np.isfinite(norm).all()
    z/=norm
    return np.einsum('id,ijd->ij',z[d['q']],z[d['r']])


def shortcuts(d,read):
    ids=d['ids']
    people=d['names'].ravel()
    who=np.isin(ids,people)
    mention=ids[np.arange(len(ids)),who.argmax(1)]
    script=np.full(len(ids),-1)
    for i,x in enumerate(read):
        names=x[np.isin(x,people)]
        prep=x[np.isin(x,d['prep'])]
        if len(names)==1:
            script[i]=names[0]
        elif len(names)==2 and len(prep)==1:
            script[i]=names[int(prep[0]==d['prep'][1])]
    def equal(v):
        left=v[d['q'],None]
        return ((left==v[d['r']])&(left>=0)).astype(float)
    # Sparse cosine of token counts. Preserve multiple appearances.
    match=lambda x,y:(x[...,None]==y[...,None,:]).sum((-2,-1))
    x,y=ids[d['q'],None],ids[d['r']]
    return dict(First=equal(ids[:,0]),Mention=equal(mention),Rule=equal(script),
                Counts=match(x,y)/np.sqrt(match(x,x)*match(y,y)))


def vote(s,y):
    assert s.shape==(len(y),2) and np.isfinite(s).all()
    margin=(s[:,1]-s[:,0])*(2*y-1)
    return np.where(abs(margin)<=TOL,.5,(margin>0).astype(float))


def describe(name,d,hit,blocks):
    mask=blocks[d['block']]
    pairs=hit[mask].reshape(-1,2)
    assert len(pairs) and np.all(mask[::2]==mask[1::2])
    def rate(*masks):
        subset=mask.copy()
        for m in masks:
            subset&=m
        assert subset.any()
        return float(hit[subset].mean())
    z=dict(total=rate(),n=int(mask.sum()),ties=int((pairs==.5).sum()),
           paired=float((pairs==1).all(-1).mean()),
           positions=[rate(d['position']==j) for j in range(4)])
    if name=='Two':
        same,rev=~d['inverse'],d['inverse']
        z.update(direction=[rate(m) for m in (same,rev)],
                 crossing=[[rate(m,d['moved']==p) for p in (False,True)] for m in (same,rev)],
                 verbs={v:[rate(m,d['block']//32==i) for m in (same,rev)]
                        for i,(v,_) in enumerate(VERBS)})
    return z


def measure(name,d,s,blocks):
    h=vote(s,d['y'])
    return dict(eligible=describe(name,d,h,blocks),full=describe(name,d,h,np.ones_like(blocks))),h


def opportunity(s):
    return s['total']>=.7 and min(s['positions'])>=.6 and s['paired']>=.4


def decide(one,two):
    gates=dict(single=one['total']>=.9,both=min(two['direction'])>=.7,
               crossed=min(sum(two['crossing'],[]))>=.6,
               verbs=min(z[1] for z in two['verbs'].values())>=.55)
    return dict(gates=gates,decision='success' if all(gates.values()) else 'negative')


def qualify(name,d,read,blocks):
    opp=dict(total=.70,positions=[.6,.8,.8,.6],paired=.4)
    assert opportunity(opp)
    for k,bad in dict(total=.69,positions=[.5,.7,.7,.9],paired=.39).items():
        assert not opportunity(dict(opp,**{k:bad}))
    z=dict(direction=[.8,.7],crossing=[[.8,.8],[.6,.8]],verbs={'gave':[.8,.55]})
    assert decide(dict(total=.9),z)['decision']=='success'
    assert decide(dict(total=.89),z)['decision']=='negative'
    for k,bad in dict(direction=[.8,.69],crossing=[[.8,.8],[.5,.9]],verbs={'gave':[.8,.54]}).items():
        assert decide(dict(total=1.),dict(z,**{k:bad}))['decision']=='negative'
    data=shortcuts(d,read)
    in_scope=blocks[d['block']]
    for x,target in ((data['Rule'],1.),(-data['Rule'],0.),(data['Rule']*0,.5)):
        assert (vote(x,d['y'])[in_scope]==target).all()
    np.testing.assert_array_equal(vote(data['Mention'],d['y']),~d['inverse'])
    assert np.all(vote(np.zeros_like(data['Rule'])+[1,0],d['y']).reshape(-1,2).mean(1)==.5)
    if name=='Two':
        assert (vote(data['Counts'],d['y'])==.5).all()
    return data
