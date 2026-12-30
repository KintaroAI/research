"""CPU tests for paired practice rows, boundaries and a weighted gradient."""
import numpy as np
import torch
import recsa_practice as practice
from recsa_resume import checks,coach


def test():
    checks()
    rng = np.random.default_rng(1)
    text = rng.integers(0,10000,40000,dtype=np.uint16)
    a = np.full(4,1000)
    b = a+np.array([58,368,58,368])
    gap = np.array([3072,3072,128,128])
    left = np.array([0,401,42,0])
    cut = np.where(np.arange(4)%2==0,a+24,b-24)
    plan = dict(a=a,b=b,start=np.arange(4)*4100+5000,left=left,gap=gap,cut=cut,target=left+gap+128+b-a)
    pair = practice.batch(text,plan,True)
    assert pair.shape==(2,4,4097)
    for i,q in enumerate(plan['target']):
        assert (pair[:,i,q]==text[b[i]]).all()
        assert pair[0,i,q-(b[i]-a[i])]==pair[1,i,q-gap[i]-(b[i]-a[i])]==text[a[i]]
    loss = torch.arange(4096,dtype=torch.float32,requires_grad=True)
    objective,word = coach.combine(loss,torch.tensor(1741))
    objective.backward()
    assert word==1740
    expected = torch.ones_like(loss)
    expected[1740] = 129
    torch.testing.assert_close(loss.grad,expected/4224)
    print('F446 paired placement, weighted gradients and decisions passed.')


if __name__=='__main__':
    test()
