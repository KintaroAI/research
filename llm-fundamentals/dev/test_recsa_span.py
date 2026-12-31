"""F559. Numerical and geometric checks, with no model, archive or corpus required."""
import torch
import numpy as np
import recsa_spanread as read
import recsa_spanscore as score
from recsa_contstory import N,COUNT,Q
from recsa_bands import rotations


def fixtures():
    choices = [0,7,8,16,24,31,32,511,512,15359,15360,15620,15743]
    at = torch.tensor([choices*(COUNT//len(choices)+1)])[:,:COUNT].contiguous()
    geo = read.layout(at)
    parent,wide,ix,time = geo
    for j,t in enumerate(at[0].tolist()):
        width = 32 if t<15360 else 8
        assert wide[0,j].item()==(width==32)
        start = t-t%width
        assert ix[0,j,:width].tolist()==list(range(start,start+width))
        assert time[0,j,:width].tolist()==list(range(Q[j]-128+start-t//8*8,Q[j]-128+start-t//8*8+width))
        assert parent[0,j]==sum(t>=high for high in read.PARENTS)
    leaves = torch.arange(32.).view(1,1,1,32,1).expand(1,1,COUNT,-1,-1)
    full,mean,stride = read.restrict(leaves,wide)
    assert full[0,0,1,:,0].tolist()==list(range(32))
    assert mean[0,0,1,:,0].tolist()==[1.5+j*4 for j in range(8)]
    assert stride[0,0,1,:,0].tolist()==[1+j*4 for j in range(8)]
    for name in (stride,mean):
        assert name[0,0,12,:,0].tolist()==list(range(8))
    # Zero query. The only nonzero values are in the removed parent.
    # The denominator includes the other 95 old slots and the causal band.
    k = torch.zeros(1,1,N,64)
    v = torch.zeros_like(k)
    v[0,0,:32,0] = torch.arange(32.)
    q = torch.zeros(1,1,3*COUNT,64)
    g = read.layout(torch.full_like(at,14))
    z = read.selected((k,v),(q,q,q),rotations(N,'cpu'),g)[0,0,:,0].view(3,COUNT)
    trial = z*(torch.arange(COUNT)+513+8*96)
    torch.testing.assert_close(trial,torch.tensor([[124.],[124.],[120.]]).expand_as(trial),rtol=1e-5,atol=1e-5)
    return len(choices)


def decisions():
    ok = [.001,.0001]
    close = [-.001,-.0011]
    low = [-.0012,-.0014]
    assert set(score.decide(ok,[.0005,.0004],ok,ok).values())=={'success'}
    assert score.decide(ok,[.00049,.0001],ok,low)==dict(gain='negative',safety='negative')
    assert score.decide([.00099,.0003],ok,ok,close)==dict(gain='negative',safety='inconclusive')
    assert score.decide([.0011,0],ok,ok,ok)['gain']=='inconclusive'
    assert score.decide(ok,[.0005,-.01],ok,ok)['gain']=='inconclusive'
    assert score.confidence(np.repeat([[1.],[3.]],COUNT,1),np.array([[0,1],[1,0]]))==[2.]*3
    return 6


if __name__=='__main__':
    print('F559',fixtures(),'layouts and',decisions(),'decision checks passed')
