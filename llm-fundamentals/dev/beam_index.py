"""Balanced offline construction and genuinely restricted queries. Labels never enter this module."""
import numpy as np

BEAMS=(1,2,4,8,16,32,64,128)
KINDS=('Order','Shuffle','Grouped','Miswired')


def cost(b):
    assert b in BEAMS
    return sum(min(2**i,2*b) for i in range(1,8)),3*b


def units(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(n).all()
    return x/np.where(n>0,n,1.)


def partition(bank,ids):
    # Sorted input enforces source order in every selection tie.
    ids=np.sort(ids)
    x=bank[ids]
    a=x[(x@x.mean(0)).argmin()]
    b=x[(x@a).argmin()]
    for i in range(5):
        order=np.argsort(-(x@(a-b)),kind='stable')
        left,right=np.split(order,2)
        if i!=4:
            a,b=units(np.stack((x[left].mean(0),x[right].mean(0))))
    return ids[left],ids[right]


def topology(bank,arrangement,side):
    assert len(bank)==384 and arrangement in KINDS
    ids=np.arange(len(bank))
    if arrangement=='Shuffle':ids=np.random.default_rng(3361+side).permutation(ids)
    nodes=[ids]
    for _ in range(7):
        nodes=[t for k in nodes for t in (partition(bank,k) if arrangement in ('Grouped','Miswired')
                                         else np.split(k,2))]
    return np.array(nodes,dtype='<i2')


def index(bank,arrangement,side):
    leaves=topology(bank,arrangement,side)
    assert leaves.shape==(128,3)
    np.testing.assert_array_equal(np.sort(leaves.ravel()),np.arange(len(bank)))
    source=bank
    if arrangement=='Miswired':
        source=bank[np.random.default_rng(3363+side).permutation(len(bank))]
    sums=np.zeros((256,bank.shape[1]),'f8')
    sums[128:]=source[leaves].sum(1)
    for i in range(127,1,-1):
        sums[i]=sums[2*i]+sums[2*i+1]
    summary=units(sums[2:]).astype('<f2')
    for d in range(1,8):
        n=2**d
        expected=source[leaves].reshape(n,-1,bank.shape[1]).sum(1)
        np.testing.assert_allclose(summary[n-2:2*n-2],units(expected),atol=.0005,rtol=0)
    return leaves,summary


def dot(q,bank,candidates):
    scores=np.empty(candidates.shape,'f8')
    for start in range(0,len(q),16):
        part=slice(start,start+16)
        scores[part]=np.einsum('ij,ikj->ik',q[part],bank[candidates[part]])
    assert np.isfinite(scores).all()
    return scores


def search(q,tree,b):
    leaves,summary=tree
    active=np.ones((len(q),1),'i2')
    seen=[]
    for _ in range(7):
        kids=(active[:,:,None]*2+np.arange(2,dtype='i2')).reshape(len(q),-1)
        sim=dot(q,summary,kids-2)
        best=np.argsort(-sim,axis=1,kind='stable')[:,:b]
        active=np.take_along_axis(kids,best,axis=1)
        seen.append(kids)
    visits=np.column_stack(seen)
    selected=leaves[active-128].reshape(len(q),-1)
    assert (visits.shape[1],selected.shape[1])==cost(b)
    return visits,selected
