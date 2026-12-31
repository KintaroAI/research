"""F467. One beam with a fixed sum of survivor counts, no changes to the stored index."""
from time import perf_counter

import numpy as np

from runstream_tree import BLOCK,budget,choose,dot,height,unit

ARMS = ('Even','Early','Late')
MIDDLE = dict(Even=(64,)*6,Early=(80,)*3+(48,)*3,Late=(48,)*3+(80,)*3)
STOPS = (56,64)
eq = np.testing.assert_array_equal


def shape(wave):
    assert wave in STOPS and height(wave*BLOCK)==13
    return [(wave*BLOCK//3+(1<<h)-1)>>h for h in range(12,-1,-1)]


def schedule(wave,arm):
    widths = shape(wave)[:6]+list(MIDDLE[arm])+[64]
    candidates = [2]+[v*2 for v in widths[:-1]]
    assert sum(widths[6:12])==384
    assert all(a<=b and a<=c for a,b,c in zip(widths,candidates,shape(wave),strict=True))
    dots = sum(candidates)+192
    assert dots==sum(budget(wave*BLOCK))
    # Final two are sorted among 192. Record both counts and the
    # comparison-sort scaling term. Neither implies exact runtime.
    entries = np.array(candidates+[192])
    return dict(keep=widths,sort=entries.tolist(),dots=dots,
                sort_work=float((entries*np.log2(entries)).sum()),positions=1302)


def layers(wave,flat):
    sizes = shape(wave)
    assert flat.shape==(sum(sizes),128)
    return np.split(flat,np.cumsum(sizes)[:-1])


def search(wave,arm,tree,order,keys,v):
    q = unit(v)
    active = np.zeros((len(q),1),'<i4')
    route = []
    cost = schedule(wave,arm)
    for depth,(field,limit) in enumerate(zip(tree,cost['keep'],strict=True),1):
        kids = (2*active[:,:,None]+np.arange(2,dtype='<i4')).reshape(len(q),-1)
        mask = kids>=len(field)
        value = dot(q,field,np.minimum(kids,len(field)-1))
        value[mask] = -np.inf
        take = np.argsort(-value,axis=1,kind='stable')[:,:limit]
        active = np.take_along_axis(kids,take,axis=1)
        assert active.max()<len(field) and kids.shape[1]==cost['sort'][depth-1]
        route.append(np.where(mask,-1,kids+(1<<depth)))
    visited = order[active].reshape(len(q),192)
    assert order.size==wave*BLOCK and visited.max()<order.size
    return np.hstack(route),visited,choose(keys,q,visited,'Regroup')


def timings(wave,tree,order,keys,v):
    def run(arm):
        start = perf_counter()
        search(wave,arm,tree,order,keys,v[:256])
        return perf_counter()-start
    run('Even')
    times = {k:[] for k in ARMS}
    for j in range(3):
        for arm in ARMS[j:]+ARMS[:j]:
            times[arm].append(run(arm))
    return times


def lost(wave,arm,order,path,visited,source):
    """First eliminated true branch, 14 for reached, 0 for missing or pending.

    An expanded branch leaves a left child in the next depth's traces.
    This diagnostic is called only once routing and pricing are complete.
    """
    inverse = np.empty(order.size,'i4')
    inverse[order.ravel()] = np.arange(order.size)//3
    valid = (source>=0)&(source<order.size)
    group = inverse[np.where(valid,source,0)]
    widths = schedule(wave,arm)['sort'][:-1]
    traces = np.split(path,np.cumsum(widths)[:-1],axis=1)
    alive = np.ones(len(path),bool)
    first = np.full(len(path),14,'i1')
    for depth in range(1,14):
        if depth==13:
            retained = (visited==source[:,None]).any(1)
        else:
            parent = (1<<depth)+(group>>(13-depth))
            retained = (traces[depth]==2*parent[:,None]).any(1)
        assert not (valid&retained&~alive).any()
        first[alive&~retained] = depth
        alive = retained
    first[~valid] = 0
    assert (first[valid]>=7).all()
    return first


def exact(wave,keys,v,source):
    """Offline rank. Score one entire prefix per available positive.

    Recompute true scores and close contenders by the same direct
    multiplication and sum as the deployed finalist selection.
    """
    n = wave*BLOCK
    raw = keys[:n].astype('f8')
    assert raw.shape==(n,128)
    eligible = np.flatnonzero((source>=0)&(source<n))
    out = np.zeros(len(source),'<i4')
    checks = np.zeros_like(out)
    address = np.arange(n)
    for i in range(0,len(eligible),64):
        ix = eligible[i:i+64]
        q = unit(v[ix])
        y = source[ix]
        ref = (q*raw[y]).sum(1)
        scores = q@raw.T
        # Norms of the folded keys are <= 2.01. The band is much
        # wider than the FP64 accumulation error for 128 terms.
        assert np.isfinite(scores).all() and np.abs(scores).max()<2.01
        rows,cols = np.nonzero(np.abs(scores-ref[:,None])<1e-10)
        checks[ix] = 1+np.bincount(rows,minlength=len(ix))
        assert (checks[ix]>=2).all()
        scores[rows,cols] = (q[rows]*raw[cols]).sum(1)
        eq(scores[np.arange(len(ix)),y],ref)
        ahead = (scores>ref[:,None])|((scores==ref[:,None])&(address<y[:,None]))
        out[ix] = 1+ahead.sum(1)
    return out,checks
