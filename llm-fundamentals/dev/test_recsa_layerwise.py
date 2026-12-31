"""F480. Compare the block kernel to a masked attention reference on CPU."""
import torch
from torch.nn import functional as F
from recsa_blocks import block_attention,decisions,outside


def reference():
    g = torch.Generator().manual_seed(4801)
    for n,c in [(48,8),(8,8),(384,128)]:
        q,k,v = [torch.randn(2,2,n,64,dtype=torch.float64,generator=g).requires_grad_()
                 for _ in range(3)]
        r = torch.randn(n,32,dtype=torch.float64,generator=g)
        got = block_attention(q,k,v,torch.stack((r.cos(),r.sin())),c)
        pos = torch.arange(n)
        mask = (pos<=pos[:,None])&((pos//c)>=pos[:,None]//c-1)
        def apply(z):
            left,right = z.chunk(2,dim=-1)
            return torch.cat((left*r.cos()-right*r.sin(),right*r.cos()+left*r.sin()),dim=-1)
        want = F.scaled_dot_product_attention(apply(q),apply(k),v,attn_mask=mask)
        torch.testing.assert_close(got,want,rtol=1.e-10,atol=1.e-10)
        grad = torch.randn(got.shape,generator=g,dtype=got.dtype)
        a,b = [torch.autograd.grad((y*grad).sum(),(q,k,v)) for y in (got,want)]
        for left,right in zip(a,b,strict=True):
            torch.testing.assert_close(left,right,rtol=1.e-10,atol=1.e-10)
    assert not outside(639,0) and outside(640,127)
    assert not outside(640,128) and outside(1023,383)


def guards():
    x = dict(short=2.,long=2.,all=90,Lead4096=90,Lead16384=90)
    y = dict(x,all=100,long=2.04,Lead4096=100,Lead16384=100)
    s = {'Tree':{'long':[.04,.01]},'Local':{'all':[.04,.01]}}
    def trial(far=5):
        return decisions(x,y,dict(x,long=1.99),dict(x,all=80),s,far)
    assert set(trial().values())=={'success'}
    assert trial(4)['reach']=='negative'
    s['Local']['all'][1] = 0.
    assert trial()['reach']=='inconclusive'
    x['Lead4096'] = 89
    assert trial()['quality']==trial()['dense']=='negative'
    x['Lead4096'] = 90
    x['long'] = 2.015
    y['long'] = 2.05
    assert trial()['quality']=='success' and trial()['dense']=='negative'


if __name__=='__main__':
    reference()
    guards()
    print('Local masks, exact gradients, causal reach and point/interval checks passed.')
