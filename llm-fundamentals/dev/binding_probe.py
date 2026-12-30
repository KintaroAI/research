"""F372. Lookup takes content keys and addresses. Role labels are for scoring only."""
import numpy as np

from binding_panel import choices
from binding_head import ARMS

TOL=1e-9
eq=np.testing.assert_array_equal


def unit(x):
    x=x.astype(float)
    den=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(den).all() and (den>0).all()
    return x/den


def pilot(a,target):
    x,y=unit(a.reshape(32,2,64,-1)).transpose(1,0,2,3)
    sim=x@y.swapaxes(-2,-1)
    best=sim.max(-1,keepdims=True)-sim<=TOL
    wins=np.take_along_axis(best/best.sum(-1,keepdims=True),target[...,None],axis=-1)
    return dict(rate=float(wins.mean()),ties=int((best.sum(-1)>1).sum()))


def maximum(two):
    gap=two[...,1]-two[...,0]
    assert np.isfinite(gap).all()
    return np.where(abs(gap)<=TOL,.5,(gap>0).astype(float))


def assignment(x,q,r,exact):
    if not exact:
        x=unit(x)
    match=[]
    for option in (x[r],x[r][:,:,::-1]):
        # Exact is only for the two deterministic diagnostics.
        score=(x[q,None]==option) if exact else (x[q,None]*option).sum(-1)
        match.append(score.sum(-1))
    return np.stack(match,-1)


def lookup(content,addresses,q,r,exact=False):
    """No labels or decoded content used on the learned path."""
    sim=assignment(addresses,q,r,exact)
    swap=maximum(sim)
    keys=unit(content.reshape(len(content),-1)).reshape(content.shape)
    score=[]
    for option in (keys[r],keys[r][:,:,::-1]):
        score.append((keys[q,None]*option).sum((-1,-2)))
    value=score[0]*(1-swap)+score[1]*swap
    return dict(sim=sim,swap=swap,value=value,pick=maximum(value))


def measure(z,roles,q,r):
    # Which of the two assignments kept each actor in the same slot?
    need=(roles[q,0,None]!=roles[r,0])
    actor=1-abs(need.astype(float)-z['swap'])
    hit=1-abs(q%2-z['pick'])
    aligned=q//2%2==r[:,0]//2%2
    n=len(roles)
    def words(x):
        return x.reshape(8,-1).mean(1).tolist()
    def order(x):
        return [float(x[j].mean()) for j in (aligned,~aligned)]
    return dict(n=2*n,rate=float(hit.mean()),actor=float(actor.mean()),
                ties=int((hit==.5).sum()),unsure=int((actor==.5).sum()),
                words=words(hit),orders=order(hit),actor_words=words(actor),
                actor_orders=order(actor)),dict(z,actor=actor,hit=hit)


def panel(content,addresses,first,roles,shuffle):
    n=len(content)
    assert content.shape==(n,2,128) and first.shape==roles.shape==(n,2)
    s=(np.arange(n)[:,None],shuffle[:,None]^np.arange(2))
    q,r=choices(n)
    arrays,views={},{}
    for arm,a in dict(addresses,First=first,Supplied=roles).items():
        exact=arm in ('Supplied','First')
        z=lookup(content[s],a[s],q,r,exact)
        metrics,records=measure(z,roles[s],q,r)
        orig=lookup(content,a,q,r,exact)
        check,records2=measure(orig,roles,q,r)
        assert check==metrics
        for k in ('pick','actor','hit'):
            eq(records[k],records2[k])
        np.testing.assert_allclose(z['value'],orig['value'],atol=1e-12,rtol=0)
        views[arm]=metrics
        arrays.update({arm+'-'+field:v for field,v in records.items()})
    assert views['Supplied']['actor']==1.
    if np.array_equal(roles,first):
        assert views['First']==views['Supplied']
    return views,arrays


def decision(views):
    result={}
    for name in ('Original','Fresh'):
        v=views[name]
        u=v['Matched']
        gap=u['rate']-max(v['Initial']['rate'],v['Displaced']['rate'])
        gates=dict(total=u['rate']>=.75,order=min(u['orders'])>=.7,actor=u['actor']>=.9,
                   lead=gap>=.1-1e-12)
        result[name]=dict(gates=gates,gap=gap,passed=all(gates.values()))
    passed=all(check['passed'] for check in result.values())
    return dict(panels=result,decision='success' if passed else 'negative')


def controls():
    # Two synthetic actors and meanings. The content label is a perfect topic key.
    n=256
    i=np.arange(n)
    topic=i[:,None]//2%2^np.arange(2)
    actors=topic^(i[:,None]%2)
    opposite=actors^(i[:,None]//4%2)
    content=np.eye(128)[topic]
    a=dict(Exact=np.eye(2)[actors],Wrong=np.eye(2)[opposite],Constant=np.ones((n,2,2)))
    views,_=panel(content,a,np.zeros_like(actors),actors,np.random.default_rng(19).integers(2,size=n))
    assert views['Exact']['rate']==views['Exact']['actor']==1.
    assert views['Wrong']['rate']==views['Wrong']['actor']==0.
    assert views['Constant']['rate']==views['Constant']['actor']==.5
    assert views['First']['unsure']==1024 and views['First']['ties']==512
    good=dict(rate=.75,actor=.9,orders=[.7,.8])
    arms=dict(Matched=good,Initial=dict(rate=.65),Displaced=dict(rate=.65))
    pair=dict(Original=arms,Fresh=arms)
    assert decision(pair)['decision']=='success'
    for name in pair:
        for attr,value in dict(rate=.74,actor=.899,orders=[.8,.699]).items():
            bad=dict(arms,Matched=dict(good,**{attr:value}))
            assert decision(dict(pair,**{name:bad}))['decision']=='negative'
        for k in ARMS[:2]:
            bad=dict(arms,**{k:dict(rate=.651)})
            assert decision(dict(pair,**{name:bad}))['decision']=='negative'
