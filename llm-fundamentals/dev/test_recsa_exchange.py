"""F513. Check the whole-pair design and the address-only intervention."""
import numpy as np
import torch
from recsa_exchange import Schedule,interval,decide,counterpart,reserve


def gates():
    assert decide([19,1,37],20)=='negative'
    assert decide([20,0,40],20)=='inconclusive'
    assert decide([.01,.001,.02],.01)=='success'
    assert decide([.009,.001,.02],.01)=='negative'
    assert interval(np.array([1,1,1,-1,-1,-1]))==[0,0,0]
    for n in (64,384):
        c = counterpart(n)
        assert np.array_equal(c[c],np.arange(n)) and (abs(c-np.arange(n))==n//2).all()


def check():
    gates()
    # One head. Check current path and that each retained address is causal, including
    # unopened coarser groups. No dense matrix or donor values are required.
    torch.manual_seed(513)
    q,k = torch.randn(2,1,1,4096,8)
    keys,_,_ = reserve.core.build(k,None,None,8,8)
    trace = Schedule()
    for t in torch.arange(4096).split(256):
        for lvl,ix,z,valid,kept in trace.capture(keys,q[:,:,t],t,'Search16'):
            assert ((ix==t[:,None]//8**lvl)&(valid&~kept if lvl else kept)).any(-1).all()
            assert ((ix+1)*8**lvl<=t[:,None]+1)[kept].all()
    assert torch.stack(trace.current).all()
    for _,ix,valid,keep in trace.nodes:
        assert (keep<=valid).all() and ix.shape==keep.shape


if __name__=='__main__':
    check()
    print('Pairing, whole-swap resampling, mandatory current path and verdict boundaries passed')
