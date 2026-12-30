"""F339. Balanced immutable indexes at several sizes, counting all visited vectors."""
import numpy as np
import beam_index as beam

WIDTHS=(1,4,8,16,32,64)
SIZES=tuple(384*4**j for j in range(5))
KINDS=('Order','Grouped')


def height(size):
    d=(size//3).bit_length()-1
    assert size==3*(1<<d) and d>0
    return d


def cost(size,b):
    d=height(size)
    return sum(min(1<<i,2*b) for i in range(1,d+1)),3*min(b,1<<d)


def construct(keys,kind):
    n,h=len(keys),height(len(keys))
    assert kind in KINDS
    ids=np.arange(n,dtype='i4')
    if kind=='Grouped':
        for d in range(h):
            for group in ids.reshape(1<<d,-1):
                a,b=beam.partition(keys,group)
                group[:]=np.r_[a,b]
    np.testing.assert_array_equal(np.sort(ids),np.arange(n))
    layout=ids.reshape(-1,3)
    count=1<<h
    summary=np.empty((2*count-2,keys.shape[1]),'<f2')
    sums=keys[layout].sum(1)
    while count>=2:
        summary[count-2:2*count-2]=beam.units(sums)
        sums=sums[::2]+sums[1::2]
        count//=2
    np.testing.assert_allclose(sums[0],keys.sum(0),atol=1e-8)
    assert np.isfinite(summary).all()
    return layout,summary


def query(q,index,b):
    leaves,sums=index
    n=leaves.size
    h=height(n)
    active=np.ones((len(q),1),'i4')
    trace=[]
    for _ in range(h):
        kids=(active[:,:,None]*2+np.array([0,1],'i4')).reshape(len(q),-1)
        sim=beam.dot(q,sums,kids-2)
        which=np.argsort(-sim,axis=1,kind='stable')[:,:b]
        active=np.take_along_axis(kids,which,axis=1)
        trace.append(kids)
    path=np.column_stack(trace)
    selected=leaves[active-len(leaves)].reshape(len(q),-1)
    assert (path.shape[1],selected.shape[1])==cost(n,b)
    return path,selected
