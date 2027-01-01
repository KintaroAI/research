"""F444. A second, query-independent tree indexes the locator's context vectors."""
import numpy as np

ARMS = ('Time','Shuffle','Group')
WIDTH = 8


def bucket(x):
    return np.einsum('ij,ij->i',x,x)


def levels(keys,arm,seed, *, order_only=False):
    """Build before seeing the query. F614 can request only the leaf order."""
    assert arm in ARMS and len(keys)>1
    rows = np.arange(len(keys))
    if arm=='Shuffle':
        rows = np.random.default_rng(seed).permutation(rows)
    keys = keys.astype(np.float64)
    size = np.array([len(keys)])
    result = []
    while size.max()>1:
        n = len(size)
        parent = np.arange(n)
        first = size.cumsum()-size
        half = np.maximum(1,size//2)
        if arm=='Group':
            # Batched splits by node size. Only two sizes per tree level.
            for m in np.unique(size):
                if m<2:
                    continue
                ix = first[size==m,None]+np.arange(m)
                sub = keys[rows[ix]]
                centers = sub.mean(1)
                def farthest(o):
                    r = bucket((sub-o[:,None]).reshape(-1,keys.shape[1])).reshape(len(ix),m)
                    return sub[np.arange(len(ix)),r.argmax(1)]
                a = farthest(centers)
                direction = a-farthest(a)
                distance = np.einsum('ijk,ik->ij',sub,direction)
                # Retain previous order for equal projections, including exact duplicates.
                med = np.partition(distance,m//2,axis=1)[:,m//2,None]
                below = distance<med
                equal = distance==med
                lo = below|(equal&(equal.cumsum(1)<=m//2-below.sum(1,keepdims=True)))
                current = rows[ix]
                rows[ix] = np.c_[current[lo].reshape(-1,m//2),current[~lo].reshape(-1,m-m//2)]
        size = np.stack([half,size-half],1).reshape(-1)
        valid = size>0
        size = size[valid]
        if order_only:
            continue
        starts = size.cumsum()-size
        x = np.add.reduceat(keys[rows],starts,axis=0)
        x /= np.maximum(1.e-12,np.linalg.norm(x,axis=1,keepdims=True))
        # Retain each leaf key exactly, avoiding any additional normalization.
        x[size==1] = keys[rows[starts[size==1]]]
        # Child indices for active parents. -1 is a missing sibling.
        children = np.full(n*2,-1)
        children[valid] = np.arange(len(size))
        result.append((children.reshape(n,2),x))
    return result,rows


def search(tree,q,width=WIDTH):
    """Only gather and score the children of the live beam."""
    path,rows = tree
    keep = np.array([0])
    cost = 0
    for children,reps in path:
        active = children[keep].reshape(-1)
        active = active[active>=0]
        s = reps[active]@q
        cost += len(active)
        assert np.isfinite(s).all()
        chosen = np.lexsort((active,-s))[:width]
        keep = active[chosen]
    return rows[keep],cost


def examples():
    for arm in ARMS:
        rng = np.random.default_rng(1)
        for m in [2,3,7,15,16,33,66,101]:
            keys = rng.standard_normal((m,8)).astype('f4')
            q = rng.standard_normal(8)
            path,rows = tree = levels(keys,arm,4)
            assert len(path)==(m-1).bit_length()
            np.testing.assert_array_equal(np.sort(rows),np.arange(m))
            np.testing.assert_array_equal(path[-1][1],keys[rows])
            rank,cost = search(tree,q,m)
            np.testing.assert_array_equal(rank,np.argsort(-(keys@q)))
            assert cost==sum(len(v) for _,v in path)
            assert search(tree,q)[1]<=2*WIDTH*len(path)
        tie = levels(np.ones((23,3)),arm,4)
        np.testing.assert_array_equal(search(tie,np.ones(3),23)[0],tie[1])
    return len(ARMS)
