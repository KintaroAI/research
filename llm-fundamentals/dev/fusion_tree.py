"""F385. Route using the learned average-linkage placement or the same leaves rearranged."""
import numpy as np
from word_hierarchy import hierarchy


def placements():
    rng=np.random.default_rng(3851)
    random=rng.permuted(np.broadcast_to(np.arange(16),(12,256,16)),axis=2)
    return np.concatenate((np.tile(np.arange(16),(12,1,1)),random),axis=1)


def route(sim,tree,positions):
    """Evaluate every branch, including the ones a lazy descent would skip."""
    assert sim.shape[1]==16 and tree.shape==(15,2) and positions.shape[1]==16
    eq=np.testing.assert_array_equal
    eq(np.sort(positions),np.tile(np.arange(16),(len(positions),1)))
    score=np.empty((len(sim),len(positions),31))
    dest=np.empty(score.shape,np.int16)
    count=np.ones(31,int)
    score[:,:,:16]=sim[:,positions]
    dest[:,:,:16]=positions[None]
    for j,(l,r) in enumerate(tree,16):
        assert 0<=l<r<j
        a,b=score[:,:,l],score[:,:,r]
        count[j]=count[l]+count[r]
        score[:,:,j]=(a*count[l]+b*count[r])/count[j]
        dest[:,:,j]=np.where(b-a>1e-9,dest[:,:,r],dest[:,:,l])
    assert count[-1]==16 and np.isfinite(score).all()
    return dest[:,:,-1]


def controls():
    n=np.arange(30).reshape(15,2)
    s=np.zeros((2,16))
    s[0,[0,1,8,9]]=[.9,.8,.7,.6]
    perms=np.tile(np.arange(16),(2,1))
    perms[1,[1,10]]=perms[1,[10,1]]
    np.testing.assert_array_equal(route(s,n,perms),[[0,8],[0,0]])
    tree=hierarchy(np.repeat(np.eye(8),2,axis=0))
    eq=np.testing.assert_array_equal
    eq(tree[:8],n[:8])
    near=np.zeros((1,16))
    near[0,1]=.9e-9
    eq(route(near,n,perms[:1]),[[0]])
    near[0,1]=1.1e-9
    eq(route(near,n,perms[:1]),[[1]])
