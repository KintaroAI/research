"""F499. Exact fixtures including partial and uneven groups."""
import torch
import numpy as np

import recsa_variant as v


def fixtures():
    torch.manual_seed(4981)
    pool = v.core.Pooler().eval().requires_grad_(False)
    with torch.no_grad():
        pool.last.weight.normal_(0,.01)
    for n in (37,529):
        q,k,x = torch.randn(3,1,2,n,64)
        freq = torch.arange(n)[:,None]*10000.**(-torch.arange(32)/32)
        rot = torch.stack((freq.cos(),freq.sin()))
        ref = v.core.dense_attention(q,k,x,rot)
        for arm in v.VARIANTS:
            p = pool if arm in ('Pooled','Adapted') else None
            y,w = v.read(q,k,x,rot,arm,p,True,True)
            if n==37:
                torch.testing.assert_close(y,ref,rtol=1.e-5,atol=3.e-6)
            if arm in ('Rank','Pooled'):
                assert torch.equal(y,v.core.sparse(q,k,x,rot,p,chunk=256))
            if arm.endswith('Count'):
                mean,_ = v.read(q,k*0,x,rot,arm,None)
                true = x.double().cumsum(-2)/torch.arange(1,n+1)[:,None]
                torch.testing.assert_close(mean,true.float(),atol=1.e-6,rtol=1.e-5)
            after = k.clone()
            after[:,:,n//2:] *= -10
            changed,_ = v.read(q,after,x,rot,arm,p)
            assert torch.equal(y[:,:,:n//2],changed[:,:,:n//2])
            assert (w[:,:,0]>=w[:,:,1]).all()
    np.testing.assert_array_equal(v.won(np.array([[[1,0],[0,1]],[[0,0],[0,1]],[[1,0],[2,1]]])),[1,0,0])
    assert v.interval(np.ones(4))==[1,1,1]
    def d(cost,limit):
        return dict(bits=[cost,0,limit],error=[0,0,.004])
    assert v.decision(d(-.05,-.01),9,10,True)=='success'
    assert v.decision(d(-.05,0),10,10,True)=='inconclusive'
    assert v.decision(d(-.05,-.01),8,10,True)=='negative'
    assert v.decision(d(.02,.02),10,10,False)=='negative'
    assert v.decision(d(.01,.02),9,10,False)=='inconclusive'
    assert v.decision(d(.01,.019),9,10,False)=='success'


if __name__=='__main__':
    fixtures()
    print('Original operators, dense and repeated-key limits, coverage and decisions passed')
