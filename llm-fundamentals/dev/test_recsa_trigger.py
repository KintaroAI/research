"""F521. The gate has no access to future tokens or the source location."""
import numpy as np
import torch
from recsa_temporary import search, places, STOP
from recsa_trigger_scores import smoke,decide


def tests():
    smoke()
    z=torch.zeros(8,2,16)
    out=decide(z,torch.arange(16)<4)
    assert out[-1][1].all()
    z[:,1]=torch.randn(8,16)
    new=decide(z,torch.arange(16)<4)
    for a,b in zip(out,new):
        assert torch.equal(a[1],b[1])
    ids=np.arange(4)+161
    k=np.eye(4)
    s,c=search(ids,k,k[:3],np.arange(3)+2)
    assert np.array_equal(s,ids[:3]) and (c>=2).all()
    addr=places(np.full(128,179))
    assert np.array_equal(addr[:,1],STOP-128)
    assert (addr[:,0]==176).all() and (addr[:,2]>=0).all()
    print('Gate, probabilities, annotation isolation and tree controls passed.')


if __name__=='__main__':
    tests()
