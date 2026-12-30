"""F382. Assign arbitrary routes and lookup tables without passing true groups into search."""
from itertools import combinations

import numpy as np

TYPES=np.tile(np.repeat(np.arange(8),4),2)
eq=np.testing.assert_array_equal


def schedule():
    rng=np.random.default_rng(3821)
    support=np.empty((12,2,16),int)
    query=np.empty((12,2,32),int)
    route=np.empty((12,2,8),int)
    ctx=np.empty((2,6,64,4),int)
    pairs=np.asarray(list(combinations(range(4),2)))
    for a in range(2):
        for w in range(64):
            x=rng.permutation(12).reshape(6,2)
            y=rng.permutation(12).reshape(6,2)+12
            for c in range(6):
                ctx[a,c,w]=np.r_[x[c],y[c]] if c%2==0 else np.r_[y[c],x[c]]
        for b in range(2):
            groups=np.stack([rng.permutation(pairs)+32*b+4*i for i in range(8)],axis=1)
            for c in range(6):
                e=6*b+c
                support[e,a]=rng.permutation(groups[c].ravel())
                query[e,a]=rng.permutation(32)+32*(1-b)
                route[e,a]=rng.permutation(8)
    addresses=np.take_along_axis(route,TYPES[support],axis=2)
    expected=np.take_along_axis(route,TYPES[query],axis=2)
    noise=rng.permuted(addresses,axis=2)
    table=np.empty((12,2,8,8),int)
    for first,second in table:
        first[:]=rng.permutation(64).reshape(8,8)
        while True:
            second[:]=rng.permutation(64).reshape(8,8)
            if (first!=second).all():
                break
    return dict(support=support,query=query,route=route,ctx=ctx,addresses=addresses,noise=noise,
                table=table,expected=expected)


def qualify(s):
    for episode in range(12):
        for a in range(2):
            bank,c=divmod(episode,6)
            demos=s['support'][episode,a]
            q=s['query'][episode,a]
            assert (demos//32==bank).all() and len(set(demos))==16
            eq(np.sort(q),np.arange(32)+32*(1-bank))
            eq(np.bincount(s['addresses'][episode,a]),np.full(8,2))
            eq(np.bincount(s['noise'][episode,a]),np.full(8,2))
            eq(np.bincount(s['expected'][episode,a]),np.full(8,4))
            ctx=s['ctx'][a,c]
            assert ((ctx<12).sum(1)==2).all() and (ctx[:,0]//12==c%2).all()
        first,second=s['table'][episode]
        eq(np.sort(first.ravel()),np.arange(64))
        eq(np.sort(second.ravel()),np.arange(64))
        assert (first!=second).all()
    for a in range(2):
        keys=s['ctx'][a].transpose(1,0,2).reshape(64,24)
        eq(np.sort(keys,axis=1),np.tile(np.arange(24),(64,1)))
        for b in range(2):
            for group in range(8):
                seen=set()
                for rows in s['support'][b*6:b*6+6,a]:
                    pair=rows[TYPES[rows]==group]%4
                    seen.add(tuple(sorted(pair)))
                assert seen==set(combinations(range(4),2))


def evidence(seed=3822,draws=5000):
    """Shared resamples across all methods. Axis and query bank vary independently."""
    rng=np.random.default_rng(seed)
    base=np.broadcast_to(TYPES[:32],(draws,2,2,32))
    permute=rng.permuted(base,axis=3).astype('i1')
    selected=(4*base+rng.integers(4,size=base.shape)).astype('i1')
    return dict(permute=permute,selected=selected)
