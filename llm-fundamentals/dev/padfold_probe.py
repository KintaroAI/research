"""F447. Pad queries without changing the stories contributing to the paired estimates."""
import numpy as np

from repfold_probe import ARMS, decide, reduce_row
from repfold_panel import ELIGIBLE as N

PAD = 1536
FULL = N//32*32
eq = np.testing.assert_array_equal


def order(verify):
    seq = np.arange(N)
    if verify:
        seq = seq[::-1]
    ids = np.concatenate((seq,seq[:PAD-N]))
    assert len(ids)%512==0 and len(ids)%32==0
    return ids


def canonical(arr, ids):
    """Restore original order and require identical outputs for the extras."""
    x = arr[np.argsort(ids[:N])]
    assert len(arr)==PAD and x.shape[0]==N
    eq(arr,x[ids],strict=True)
    return x


def changes(old,new):
    assert old.shape==new.shape and len(old)==N
    changed = (old!=new).reshape(N,-1).any(1)
    # Both the first two encoder batches and their reader batches
    # were already full in the unpadded run.
    assert not changed[:1024].any()
    return [int(changed[:FULL].sum()),int(changed[FULL:].sum())]


def outcomes(table):
    diff = table['Regroup'] - table['Wide']
    return np.stack([diff[0],diff[1],table['Regroup'][1],
                     table['Regroup-covered'][0].astype(float)-table['Wide-covered'][0]])


def bounds(before,after,draws,seed):
    u = outcomes(before)
    v = outcomes(after)
    values = np.vstack((u,v,v-u))
    assert values.shape==(12,N)
    rng = np.random.default_rng(seed)
    def block(count):
        ix = rng.integers(N,size=(count,N))
        weights = np.stack([np.bincount(r,minlength=N) for r in ix]).astype('f8')
        return weights @ values.T / N
    d = np.vstack([block(min(512,draws-i)) for i in range(0,draws,512)])
    assert len(d)==draws
    intervals = np.column_stack((values.mean(1),np.percentile(d,[2.5,97.5],axis=0).T))
    results = {}
    for label,item in zip(('before','after','change'),np.split(intervals,3),strict=True):
        p,m,r,c = item.tolist()
        x = dict(present=p,missing=m,vsRecent=r,coverage={'96':c})
        if label!='change':
            x['verdict'] = decide(x)
        results[label] = x
    return results


def summarize(before,after,delta):
    primary = bounds(before,after,5000,4432)
    robust = bounds(before,after,100000,4471)
    eq(before['asked'],after['asked'])
    eq(before['source'],after['source'])
    eq(after['recent'][0],after['recent'][1])
    eq(after['located'][0],after['located'][1])
    diff = {k: np.sum([x[k] for x in delta],axis=0).tolist() for k in delta[0]}
    return dict(primary=primary,sensitivity=robust,changes=diff,after=reduce_row(after),
                before=reduce_row(before),decision=primary['after']['verdict'],
                secondary=robust['after']['verdict'])
