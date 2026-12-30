"""F382. Retrieve a row and column independently, then read two arbitrary instruction tables."""
import numpy as np

SIZES=(1,4,24)
METHODS=('Paired','Nearest','Shuffled','Raw','Table','TFIDF','Copy','Unpaired','Visible')
BASE=('TFIDF','Table','Copy','Unpaired')
eq=np.testing.assert_array_equal


def unit(x):
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    assert (norms>0).all() and np.isfinite(norms).all()
    return x/norms


def address(x,support,query,tags):
    """The only associations supplied to the search are the support tags."""
    center=x[support].mean(0)
    demos=unit(x[support]-center)
    q=unit(x[query]-center)
    groups=demos[np.argsort(tags)].reshape(8,2,-1)
    proto=unit(groups.mean(1))
    scores=q@proto.T
    nearest=(q@groups.reshape(16,-1).T).reshape(-1,8,2).max(-1)
    return scores,nearest


def text_counts(ids,support):
    x=np.zeros((64,10000),float)
    for i,row in enumerate(ids):
        terms,n=np.unique(row,return_counts=True)
        x[i,terms]=n
    df=(x[support]>0).sum(0)
    return x*(np.log(17/(1+df))+1)


def vectors(data):
    """Each method receives the same hidden contexts except Visible."""
    return dict(Paired=data['Paired-key'],Visible=data['visible'],Raw=data['Paired-message'],
                Copy=data['Copy-key'],Unpaired=data['Unpaired-key'],Table=data['table'])


def score(methods,masked,context,support,query,tags,shuffled):
    rows=(context,np.arange(64)[:,None])
    out={}
    for k,view in methods.items():
        x=view[rows].mean(axis=1,dtype=float)
        out[k],nearest=address(x,support,query,tags)
        if k=='Paired':
            out['Nearest']=nearest
            out['Shuffled']=address(x,support,query,shuffled)[0]
    out['TFIDF']=address(text_counts(masked[rows],support),support,query,tags)[0]
    return out


def decide(scores):
    assert scores.shape[-1]==8 and np.isfinite(scores).all()
    eligible=scores.max(-1,keepdims=True)-scores<=1e-9
    return eligible.argmax(-1),eligible.sum(-1)>1


def difficulty(retrieval):
    ordered=np.sort(retrieval,axis=-1)
    gap=ordered[...,-1]-ordered[...,-2]
    return gap.argsort(axis=-1,kind='stable').argsort(axis=-1)<11


def payloads(addresses,table):
    """Lookup itself gets only addresses. Each output is an instruction ID."""
    assert addresses.shape==(12,2,32)
    return np.stack([t[:,x[:,None],y[None,:]] for t,(x,y) in zip(table,addresses,strict=True)])


def performance(hit,ties,low):
    def measures(ok):
        x=hit[ok].reshape(12,2,-1)
        mean=x.mean(-1)
        axis=mean.mean(0)
        product=mean.prod(1)
        return dict(axis=axis.tolist(),joint=float(product.mean()),product=float(axis.prod()),
                    episodes=mean.tolist(),n=x.size//2,ties=ties[ok].reshape(12,2,-1).sum((0,2)).tolist())
    return dict(all=measures(np.ones_like(hit)),ambiguous=measures(low))


def lookup(schedule,data,size):
    sim={k:np.empty((12,2,32,8)) for k in METHODS}
    for e in range(12):
        for j,d in enumerate(data):
            if size==24:
                contexts=np.tile(np.arange(24),(64,1))
            else:
                contexts=schedule['ctx'][j,e%6,:,:size]
            v=score(vectors(d),d['masked'],contexts,*(schedule[k][e,j] for k in
                    ('support','query','addresses','noise')))
            assert set(v)==set(METHODS)
            for k,x in v.items():
                sim[k][e,j]=x
    low=difficulty(sim['TFIDF'])
    truth=schedule['expected']
    goal=payloads(truth,schedule['table'])
    traces=dict(low=low,goal=goal)
    views={}
    for k,t in sim.items():
        pred,ties=decide(t)
        hit=pred==truth
        values=payloads(pred,schedule['table'])
        exact=values==goal
        assert (values[:,0]!=values[:,1]).all()
        eq(exact[:,0],exact[:,1])
        eq(exact[:,0].sum((1,2)),hit.sum(2).prod(1))
        assert not ((values[:,0]==goal[:,1])&exact[:,0]).any()
        views[k]=performance(hit,ties,low)
        for key,z in dict(sim=t,pred=pred,hit=hit,values=values).items():
            traces[k+'-'+key]=z
    return views,traces


def controls(schedule):
    from alias_schedule import TYPES
    x=np.eye(8)[TYPES]
    truth=schedule['expected']
    y=np.empty_like(truth)
    for e,j in np.ndindex(12,2):
        scores,nearest=address(x,*(schedule[k][e,j] for k in ('support','query','addresses')))
        y[e,j]=decide(scores)[0]
        eq(y[e,j],decide(nearest)[0])
        eq(y[e,j],truth[e,j])
    goal=payloads(truth,schedule['table'])
    eq(payloads(y,schedule['table']),goal)
    assert not (goal[:,0]==goal[:,1]).any()
    assert not (payloads((y+1)%8,schedule['table'])==goal).any()
    both=y.copy()
    both[:,:,:16]=(both[:,:,:16]+1)%8
    assert (payloads(both,schedule['table'])==goal).mean()==.25
    s=np.eye(8)
    s[:,0]=1-5e-10
    assert (decide(s)[0]==0).all()
    s[:,0]=1-2e-9
    eq(decide(s)[0],np.arange(8))
