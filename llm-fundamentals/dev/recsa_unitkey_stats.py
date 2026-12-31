"""F547. Paired decisions and diagnostic work."""
import numpy as np
from recsa_unitkey_search import gather,KINDS


def verdict(c,rate):
    def gate(names,values):
        if any(c[k][0]<v for k,v in zip(names,values,strict=True)):
            return 'negative'
        if any(c[k][1]<=(-.002 if k=='missing' else 0.) for k in names):
            return 'inconclusive'
        return 'success'
    outcome=dict(address=gate(['first','both','disturbed'],[100,80,80]),
                 prediction=gate(['present','balanced','missing','displaced'],[.003,.0015,-.001,.002]),
                 quantization='success' if rate>=.99 else 'negative')
    value=next(i for i in ('negative','inconclusive','success') if i in outcome.values())
    return outcome,value


def statistics(raw):
    hit=gather(raw)
    choices={k:v.sum(0).tolist() for k,v in hit.items()}
    def stacked(k):
        return np.vstack([x[k] for x in raw])
    idx=np.zeros((2,3072),int)
    for i,r in enumerate(raw):
        idx[(r['truth']<0).astype(int),r['ask']]=np.arange(3072)+i*3072
    np.testing.assert_array_equal(np.sort(idx.ravel()),np.arange(6144))
    ref=stacked('recent')
    savings={name:(ref-stacked(name+'_cost')).mean(1)[idx] for name in KINDS}
    savings['RareKeys']=stacked('reference_gain').mean(1)[idx]
    gains=savings['Unit']-savings['Sum']
    first,second=(hit['Unit'].astype(int)-hit['Sum'])[:,:2].T
    other=hit['Unit'][:,0].astype(int)-hit['Displaced'][:,0]
    vectors=dict(first=first,both=second,disturbed=other,present=gains[0],
                 missing=gains[1],balanced=gains.mean(0),
                 displaced=savings['Unit'][0]-savings['Displaced'][0],
                 rare=savings['Unit'][0]-savings['RareKeys'][0])
    draws=np.random.default_rng(5471).integers(1536,size=(5000,3072),dtype='i4')
    draws[:,1536:]+=1536
    ci={}
    for k,x in vectors.items():
        f=np.sum if x.dtype.kind=='i' else np.mean
        ci[k]=[float(f(x)),*np.percentile(f(x[draws],axis=1),[2.5,97.5]).tolist()]
    agree=int((stacked('Exact')[:,:2]==stacked('Unit')[:,:2]).all(1).sum())
    old=stacked('Sum')[:,:2]
    new=stacked('Unit')[:,:2]
    changed=(np.sort(old,axis=1)!=np.sort(new,axis=1)).any(1)
    decisions,value=verdict(ci,agree/6144)
    costs={k:dict(savings=x.mean(1).tolist(),harmed=(x<0).sum(1).tolist(),
                  better=(x>0).sum(1).tolist()) for k,x in savings.items()}
    return dict(choices=choices,performance=costs,ci=ci,decisions=decisions,decision=value,
                agree=agree,change=changed[idx].sum(1).tolist(),
                distinct=int(sum(r['unique'][0] for r in raw)),
                positions=127+63+95+2*(95+127+159+255),projections=32+64+2*(96+32))
