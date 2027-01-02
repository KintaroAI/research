"""Two-record parents for F676. Score and identity are available at write time."""
import numpy as np

from . import pointer, record


LOCAL = dict(disjoint=(0,4), matched=(0,1,4), overlap=(0,2,4))
RULES = ('none','window','words','source')
PARENTS = dict(flat=None, disjoint=4, overlap=2)


def local(strength):
    """One local group can be read. Choose it by the sum of its best two."""
    assert strength.shape[1] == 8
    row = np.arange(len(strength))[:,None]
    result = []
    for offsets in LOCAL.values():
        starts = np.array(offsets)[None,:,None]
        scores = strength[:,starts[0]+np.arange(4)]
        best = np.argsort(-scores,axis=-1,kind='stable')[...,:2]+starts
        totals = np.take_along_axis(scores, best-starts, 2).sum(2)
        result.append(best[row[:,0],totals.argmax(1)])
    result.append(np.argsort(-strength,axis=1,kind='stable')[:,:2])
    return np.stack(result,1)


def key3(x,base):
    a,b,c = x.astype('i8').transpose(2,0,1)
    assert x.max() < base and x.min() >= 0
    return (a*base+b)*base+c


def reduce_pairs(scores, keys, step):
    """Pass indices as references into immutable leaf storage.

    At a merge only referenced records are accessible. -1 marks an empty
    slot and is never admitted into a later decision.
    """
    n,m = scores.shape
    assert np.isfinite(scores).all()
    rows = np.arange(n)[:,None,None]
    node = np.broadcast_to(np.arange(m),(n,m))[...,None]
    while node.shape[1] > 1:
        count = node.shape[1]
        spans = [slice(0,count)] if step is None else record.groups(count,4,step)
        width = count if step is None else 4
        offsets = np.array([s.start for s in spans])[:,None] + np.arange(width)
        inp = node[:,np.minimum(count-1,offsets)]
        q = np.where(offsets[None,:,:,None] < count,inp,-1).reshape(n,len(spans),-1)
        strength = np.where(q >= 0, scores[rows,q], -np.inf)
        # Max then earliest source on ties, independent of the path taken.
        def pick(v):
            best = np.where(v == v.max(2,keepdims=True), q, m).min(2)
            return np.where(np.isfinite(v).any(2),best,-1)
        one = pick(strength)
        if keys is None:
            # Remove exactly one copy. Other paths can re-present the same leaf.
            win = (q==one[...,None]).argmax(2)
            np.put_along_axis(strength,win[...,None],-np.inf,axis=2)
        else:
            alias = (keys[rows,q] == keys[rows,one[...,None]])
            strength[alias] = -np.inf
        node = np.stack([one,pick(strength)],2)
    assert (node >= 0).all()
    return node[:,0]


def recursive(wire,at):
    scores = record.strength(wire)
    ids = pointer.unpack(wire)[0]
    keys = [None,np.broadcast_to(np.arange(scores.shape[1]),scores.shape),
            key3(ids,65536),key3(at,64)]
    out = np.stack([np.stack([reduce_pairs(scores,k,v) for k in keys],1)
                    for v in PARENTS.values()],1)
    # Unique-key merges apply max-per-key then top two. Unkeyed paths
    # can repeat the same observation when two parents share a child.
    assert np.array_equal(out[:,0],out[:,1])
    assert np.array_equal(out[:,0,1:],out[:,2,1:])
    return out
