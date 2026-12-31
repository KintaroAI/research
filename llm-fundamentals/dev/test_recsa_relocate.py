"""F512 controls for visibility, mass, intervention arithmetic and placement."""
import numpy as np
import torch

import recsa_deliver as run
import recsa_expose as previous
import relocate_results as result


def fixtures():
    from test_recsa_reopen import fixtures as old
    old()
    q = np.array([16381]*5)
    src = np.array([8191,8192,15743,15744,15869])
    block = run.address(q,src)
    assert np.all(block[:,1]==16125)
    assert np.array_equal(block[:,-1]>=0,[1,1,1,0,0])
    records = run.age.layout(run.N,4)[127]
    for (s,_,slot),width in zip(block[:3],[512,256,8],strict=True):
        a,n,_ = records[slot]
        assert n==width and a<=s and s+8<=a+n
    assert result.gate([[10,1,20],[10,0,21]])=='inconclusive'
    assert result.gate([[10,2,20],[9,2,20]])=='negative'
    assert result.gate([[10,2,20],[10,2,20]])=='success'
    assert result.gate([[10,2,20],[10,2,20]],False)=='negative'
    z = np.array([[[2,1],[1,2]],[[1,1],[1,2]],[[1,2],[2,1]]])
    np.testing.assert_array_equal(result.wins(z),[1,0,0])


def qualify(model,a):
    fixtures()
    x = torch.tensor(a['Gap_ids'][:2].reshape(4,-1).astype('i8'),device='cuda')
    q = torch.tensor(a['Gap_q'][:2].repeat(2),device='cuda')
    y = torch.where(torch.arange(run.N,device='cuda')[None]>q[:,None],(x+157)%10000,x)
    probe = torch.tensor([128,129,322,507],device='cuda')
    for arm in ('TrueOld','TrueNear'):
        ref = previous.forward(model,x,q,probe,arm)
        s,d = previous.places(probe,arm)
        slots = torch.stack((s,d,s//512),dim=1)
        for m,z in zip(run.forward(model,x,q,slots),ref,strict=True):
            assert torch.equal(m,z)
    t = q.cpu().numpy()
    source = np.array([64,8193,12289,t[3]-512])
    for old in (False,True):
        slots = torch.tensor(run.address(t,source,old),device='cuda')
        z,w = run.forward(model,x,q,slots)
        h,r = run.forward(model,y,q,slots)
        assert torch.isfinite(z).all() and torch.equal(z,h) and torch.equal(w,r)
        assert not w[-1].any() and torch.equal(z[-1],run.age.forward(model,x,'Age4',q)[-1])


if __name__=='__main__':
    fixtures()
    print('Real, virtual and local slot arithmetic, mass and decision boundaries passed')
