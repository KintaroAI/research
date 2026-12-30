"""F342. Row-local retrieval and paired whole-quartet evaluation."""
import numpy as np
from recall_probe import distribution
from suffix_probe import ranking

FIXED=('First','Second','Third','Recent')
EFFECTS=('chance','exchanged','Recent','Random','Swap','Suffix')


def tie_breaks(n):
    return np.random.default_rng(3424).permuted(np.tile(np.arange(4),(n,1)),axis=1)


def exchange(groups):
    """Pair distinct quartets, then exchange rows without receiving source addresses."""
    rng=np.random.default_rng(3425)
    n=len(groups)
    assert n%8==0
    sorted_rows=np.argsort(groups,kind='stable').reshape(-1,4)
    pairs=rng.permutation(n//4).reshape(-1,2)
    own=sorted_rows[pairs[:,0]]
    given=rng.permuted(sorted_rows[pairs[:,1]],axis=1)
    other=np.empty(n,dtype='i8')
    other[own]=given
    other[given]=own
    assert np.all(groups[other]!=groups) and np.array_equal(other[other],np.arange(n))
    return other,np.concatenate([own,given],axis=1)


def trigrams(records,suffix,pieces):
    def grams(row):
        text=b''.join(pieces[k] for k in row).decode('utf8','replace').casefold()
        return {text[i:i+3] for i in range(len(text)-2)}
    score=np.empty((len(suffix),4))
    for i,x in enumerate(suffix):
        query=grams(x)
        for j,current in enumerate(map(grams,records[i])):
            score[i,j]=len(current&query)/len(current|query)
    return score


def learned(p,q,ps,qs):
    n=len(q)
    cosine=np.einsum('ijk,ik->ij',p.reshape(n,4,-1),q)
    x=np.bitwise_xor(ps.reshape(n,4,-1),qs[:,None])
    match=384-np.unpackbits(x,axis=-1).sum(-1,dtype='i8')
    return cosine,match


def literals(records,suffix,logits,lex):
    n=len(suffix)
    observed=records.reshape(-1,64)
    supplied=lex.valid(observed)
    supplied[:,-1]=False
    supplied=supplied.reshape(n,4,64)
    row=np.arange(n)[:,None,None]
    loc=np.zeros((n,10000),dtype='i1')
    np.maximum.at(loc,(row,records),supplied*np.arange(1,5,dtype='i1')[None,:,None])
    valid=np.broadcast_to(lex.kind>0,(n,10000)).copy()
    valid[np.arange(n)[:,None],suffix]=False
    p=distribution(logits)*valid
    weighted=p*(loc!=0)
    word=weighted.argmax(1)
    rows=np.arange(n)
    peak=np.where(weighted[rows,word]>0,loc[rows,word]-1,3)
    top=np.argsort(-p,axis=1,kind='stable')[:,:3]
    choices=loc[rows[:,None],top]*(p[rows[:,None],top]>0)
    active=choices.any(1)
    hit=choices[rows,(choices>0).argmax(1)]
    bound=np.where(active,hit-1,3)
    assert np.array_equal(bound[active],peak[active])
    return np.column_stack([peak,bound,active]).astype('i8')


def literal_batch(records,suffix,logits,lex):
    values=[]
    for i in range(0,len(records),256):
        ix=slice(i,i+256)
        values.append(literals(records[ix],suffix[ix],logits[ix],lex))
    return np.vstack(values)


def decisions(signals):
    tie=signals['tie']
    choices={k:ranking(signals[k],tie) for k in ('Trigram','Swap','Float','Sign')}
    choices.update(Peak=signals['literal'][:,0],Index=signals['literal'][:,1],
                   Likelihood=ranking(-signals['price'].sum(-1),tie))
    for j,k in enumerate(FIXED):
        choices[k]=np.full(len(tie),j,dtype='i8')
    assert all(v.shape==(len(tie),) and v.min()>=0 and v.max()<4 for v in choices.values())
    return choices


def fetch(records,query,decision):
    return np.concatenate((records[np.arange(len(query)),decision],query),axis=1)


def decision(results):
    assert set(results)==set(EFFECTS)
    if any(row['estimate']<=0 for row in results.values()):
        return 'negative'
    if any(row['ci95'][0]<=0 for row in results.values()):
        return 'inconclusive'
    return 'success'


def limits():
    positive={k:dict(estimate=.5,ci95=[.1,.9]) for k in EFFECTS}
    assert decision(positive)=='success'
    for k in EFFECTS:
        assert decision({**positive,k:dict(estimate=0,ci95=[-.1,.2])})=='negative'
        assert decision({**positive,k:dict(estimate=.01,ci95=[0.,.2])})=='inconclusive'
    return len(EFFECTS)


def interval(delta,groups):
    cluster=delta[groups].mean(1)
    assert groups.shape==(len(delta)//8,8)
    rng=np.random.default_rng(3426)
    draw=np.empty(5000)
    for i in range(0,5000,100):
        resampled=rng.integers(len(groups),size=(100,len(groups)))
        draw[i:i+100]=cluster[resampled].mean(1)
    return dict(estimate=float(delta.mean()),ci95=np.quantile(draw,[.025,.975]).tolist())


def evaluate(scorebank,choices,truth,groups):
    n=len(truth)
    costs=np.stack([scorebank[k]['cost'] for k in FIXED],axis=1)
    assert costs.shape==(n,4,32) and np.isfinite(costs).all()
    rows=np.arange(n)
    arms={}
    address={}
    price={}
    for name,selected in {**choices,'Located':truth,'Suffix':None,'Random':None}.items():
        if name=='Random':
            cost=costs.mean(1)
            addr=np.full(n,.25)
        elif name=='Suffix':
            cost=scorebank['Suffix']['cost']
            addr=None
        else:
            cost=costs[rows,selected]
            addr=(selected==truth).astype('f8')
        value=price[name]=cost.mean(1)
        stats=dict(bits=float(value.mean()),first=float(cost[:,0].mean()),
                   position=[float(value[truth==j].mean()) for j in range(4)])
        if addr is not None:
            address[name]=addr
            stats.update(found=int(addr.sum()),by_origin=[int(addr[truth==j].sum()) for j in range(4)])
        arms[name]=stats
    stats=dict(chance=interval(address['Trigram']-.25,groups),
               exchanged=interval(address['Trigram']-address['Swap'],groups))
    for key in ('Recent','Random','Swap','Suffix'):
        stats[key]=interval(price[key]-price['Trigram'],groups)
    comparisons={}
    for k in ('Trigram','Sign','Float','Peak','Index','Likelihood','Swap','Random','Located','Suffix'):
        d=dict(saved=interval(price['Recent']-price[k],groups))
        if k in address:
            d['address_vs_trigram']=interval(address[k]-address['Trigram'],groups)
        comparisons[k]=d
    return dict(arms=arms,effects=stats,decision=decision(stats),comparisons=comparisons)
