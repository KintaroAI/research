"""F347. Compare admissions to a global beam using only existing scores."""
import numpy as np
import forest_runs as forest
import beam_index

OFFSETS=(0,43,85,128,171,213)
METHODS=('Plain','Three','First','One','Gap')
HEIGHTS=np.array([forest.scale.height(n) for n in forest.PRIMARY])
ENDS=np.cumsum(forest.PRIMARY)
LATE=range(3,9)


def placement(offset):
    assert offset in OFFSETS
    return (np.arange(forest.SIZE,dtype='<i4')+offset*384)%forest.SIZE


def build(bank,offset):
    # Rebuild only the nine published runs. Leaves point to permanent source positions.
    original=placement(offset)
    trees=[]
    start=0
    for n in forest.PRIMARY:
        trees.append(forest.sealed(start,bank[original[start:start+n]]))
        start+=n
    local,packed=forest.flatten(trees)
    return original[local],packed


def choose(value,group,d,policy):
    """d descents remain after this decision. Survivors keep their score order."""
    assert policy in METHODS and value.shape==group.shape
    rank=np.argsort(-value,axis=1,kind='stable')
    naive=rank[:,:16]
    span=1 if policy=='One' else 3
    young=[j for j in LATE if 1<=HEIGHTS[j]-d<=span]
    if policy=='Plain' or not young:
        return naive,0
    assert len(young)<=4
    if policy=='Gap':
        win=np.maximum(0,value-value[:,np.arange(value.shape[1])^1])
        bonus=np.where(np.isin(group,young),win,0.)
        return np.argsort(-value-bonus,axis=1,kind='stable')[:,:16],int((bonus>0).sum())
    assert value.shape[1]>=16
    protected=np.zeros(value.shape,bool)
    for j in young:
        eligible=group==j
        assert eligible.any(1).all()
        index=(eligible.argmax(1) if policy=='First'
               else np.where(eligible,value,-np.inf).argmax(1))
        protected[np.arange(len(value)),index]=True
    by_score=np.take_along_axis(protected,rank,axis=1)
    keep=by_score|(np.cumsum(~by_score,axis=1)<=16-len(young))
    assert (keep.sum(1)==16).all()
    return rank[keep].reshape(-1,16),int(by_score[:,16:].sum())


def search(q,slots,packed,policy):
    assert slots.shape==(32768,3) and packed.shape==(65518,512) and packed.dtype==np.float16
    ancestry=forest.layers(forest.PRIMARY,packed)
    active=np.empty((len(q),0),dtype='<i4')
    occupancy=np.zeros((len(q),6,11),dtype='u1')
    changes=[]
    path=[]
    for d in reversed(range(14)):
        incoming=np.r_[0,ENDS[:-1]][HEIGHTS==d+1]//(3<<(d+1))
        pool=np.column_stack((active,np.broadcast_to(incoming,(len(q),len(incoming)))))
        children=np.repeat(pool.astype('<i4')*2,2,axis=1)
        children[:,1::2]+=1
        value=beam_index.dot(q,ancestry[d],children)
        group=np.searchsorted(ENDS,children*(3<<d),side='right')
        rank,count=choose(value,group,d,policy)
        active=np.take_along_axis(children,rank,axis=1)
        current=np.take_along_axis(group,rank,axis=1)
        for j in LATE:
            if HEIGHTS[j]>d:
                occupancy[:,j-3,HEIGHTS[j]-d-1]=(current==j).sum(1)
        path.append(children+(32768>>d))
        changes.append(count)
    trace=np.column_stack(path)
    leaves=slots[active].reshape(len(q),-1)
    assert trace.shape==(len(q),382) and leaves.shape==(len(q),48)
    assert np.all(np.diff(np.sort(leaves,axis=1),axis=1)>0)
    return dict(visits=trace,leaves=leaves,counts=occupancy,changes=np.array(changes,'<i8'))
