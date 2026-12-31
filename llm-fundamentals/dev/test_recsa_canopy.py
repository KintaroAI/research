"""F540 small geometry and inference checks."""
import numpy as np
import torch
from recsa_merger import Merge
from recsa_canopy_model import upward
from recsa_canopy_search import COST,WIDTHS,decision,half,swap


@torch.no_grad()
def tests():
    torch.manual_seed(5402)
    model=Merge('Residual')
    keys=torch.randn(3072,128)
    for mode in ('Recursive','Local'):
        for j,node in enumerate(upward(keys,mode,model)):
            x=keys.view(len(node),-1,128).mean(1)
            torch.testing.assert_close(node,x,atol=1e-6,rtol=1e-6)
    for p in model.parameters():
        p.add_(torch.randn_like(p)*.01)
    a,b=keys[:32],keys[32:64]
    torch.testing.assert_close(model(a,b),model(b,a),atol=1e-6,rtol=1e-6)
    x,y=[list(upward(keys,arm,model)) for arm in ('Local','Recursive')]
    assert torch.equal(x[0],y[0]) and not torch.allclose(x[-1],y[-1])
    z=np.arange(32766*128,dtype='i4').reshape(-1,128)
    assert np.array_equal(swap(swap(z)),z) and np.array_equal(z[16382:],swap(z)[16382:])
    for name,width in WIDTHS.items():
        n,t=1,0
        for bound in width:
            t+=2*n
            n=min(n*2,bound)
        assert t+3*n==COST[name]
    assert decision([[60,1],[30,1]],[60,30])=='success'
    assert decision([[60,0],[30,1]],[60,30])=='inconclusive'
    assert decision([[60,1],[29,1]],[60,30])=='negative'
    assert half([-30,-30])=='success'
    assert half([-31,-31])=='negative'
    assert half([2,-31])=='inconclusive'
    print('F540 mean, propagation, exchange, cost and threshold checks passed.')


if __name__=='__main__':
    tests()
