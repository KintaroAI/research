"""F481. Distinguish strict individual recovery from matching net hit counts."""
import numpy as np

from pairpost_index import METHODS,FIELDS

ARM = ('Full','Rescore32','Rescore128',*METHODS)
Q = 768


def guards(detail,ci,space):
    full,method = detail['Full'],detail['Pair']
    n = full['hits']
    assert n>0
    perfect = method['retained']==n
    positive = min(np.subtract(method['banks'],detail['Rescore32']['banks']))>0
    success = method['hits']>=n and method['retained']*20>=19*n and positive
    bounded = ci['individual'][1]>.90 and ci['net'][1]>0 and ci['gain'][1]>0
    storage = all(r['pair']<=4*r['singleton'] for r in space)
    work = all(2*method[s]['probes']<full[s]['visits'] for s in ('present','absent'))
    return dict(perfect='success' if perfect else 'negative',
                practical=('success' if bounded else 'inconclusive') if success else 'negative',
                cost='success' if storage and work else 'negative',storage=storage,traffic=work)


def interval(hits):
    full,pair,base = [hits[k].astype('f8') for k in ('Full','Pair','Rescore32')]
    assert len(full)==2*Q
    estimates = np.stack((full,pair*full,pair,pair-.9*full,pair-base))
    rng = np.random.default_rng(4811)
    draws = rng.integers(Q,size=(5000,2,Q))
    freq = np.array([np.bincount(x,minlength=Q) for row in draws for x in row],
                    'f8').reshape(5000,2*Q)
    result = np.column_stack((estimates.mean(1),estimates@freq.T/(2*Q)))
    assert result[0].min()>0
    result[1] /= result[0]
    labels = ('full','individual','coverage','net','gain')
    return {k:[float(r[0]),*np.percentile(r[1:],[2.5,97.5]).tolist()]
            for k,r in zip(labels,result,strict=True)}


def evidence(x,k):
    top = x[k+'Top']
    truth = x['truth']
    support = truth>=0
    full = x['FullTop']
    if k in METHODS:
        reached = x[k+'Touched'].astype(bool)
        fields = list(FIELDS)
    else:
        reached = x[k+'Work'][:,4].astype(bool)
        fields = ['visits','unique','tags','ties']
    hit = (top==truth[:,None]).any(1)
    assert not hit[~support].any()
    ref = (full==truth[:,None]).any(1)
    overlap = (top[:,:,None]==full[:,None]).any(2).sum(1)
    exact = (top==full).all(1)
    summary = dict(hits=int(hit.sum()),retained=int((ref&hit).sum()),lost=int((ref&~hit).sum()),
                   added=int((hit&~ref).sum()),reached=int(reached.sum()),
                   padded_hits=int((hit&~reached).sum()),first=int((top[:,0]==truth).sum()),
                   banks=hit.reshape(2,-1).sum(1).tolist())
    for s,mask in [('present',support),('absent',~support)]:
        vals = x[k+'Work'][mask,:len(fields)]
        summary[s] = dict(zip(fields,vals.mean(0).tolist(),strict=True))
        summary[s].update(maximum=dict(zip(fields,vals.max(0).tolist(),strict=True)),
                          exact=int(exact[mask].sum()),overlap=float(overlap[mask].mean()))
    return summary,hit[support]


def assess(banks,space):
    x = {k:np.concatenate([b[k] for b in banks]) for k in banks[0]}
    support = x['truth']>=0
    eq = np.testing.assert_array_equal
    eq(support.reshape(2,-1),np.repeat(np.eye(2,dtype=bool),Q,axis=1))
    shared = x['shared'][support]
    assert shared.max()<=8
    rows,hits = {},{}
    for k in ARM:
        rows[k],hits[k] = evidence(x,k)
        rows[k]['by_shared'] = np.bincount(shared[hits[k]],minlength=9).tolist()
    ci = interval(hits)
    return dict(space=space,shared=np.bincount(shared,minlength=9).tolist(),
                rows=rows,ci=ci,decision=guards(rows,ci,space))
