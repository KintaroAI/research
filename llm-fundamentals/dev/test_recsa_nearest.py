"""F504. Independent local choices, coverage, constant-score attention and gates."""
import numpy as np
import torch

import recsa_reserve as r
from recsa_variant import read as reference


def fixtures():
    torch.manual_seed(5041)
    n = 1073
    q,k,v = torch.randn(3,1,1,n,8)
    keys,_,_ = r.core.build(k,None,None,8,8)
    rot = torch.stack((torch.ones(n,4),torch.zeros(n,4)))
    times = torch.arange(n)
    ref = reference(q,k,v,rot,'AbsoluteCount',record=True,check=True)
    for name,(width,reserved) in r.RULES.items():
        y,w,ix = r.read(q,k,v,rot,name,True,torch.tensor([n-1]),True)
        assert ix.shape==(1,1,width*8)
        if width==8:
            np.testing.assert_array_equal(w.numpy(),ref[1])
        if name=='Search8':
            assert torch.equal(y,ref[0])
        avg,_,_ = r.read(q,0*k,v,rot,name,check=True)
        torch.testing.assert_close(avg,v.cumsum(-2)/torch.arange(1,n+1)[:,None],atol=2.e-6,rtol=1.e-5)
        for lvl,ids,z,valid,kept in r.candidates(keys,q,times,name):
            if not lvl:
                continue
            for i in list(range(0,n,13))+[n-1]:
                mask = valid[0,0,i]
                actual = ids[0,0,i,mask].tolist()
                scores = z[0,0,i,mask].tolist()
                assert actual[-1]==i//8**lvl and actual==sorted(set(actual))
                forced = actual[-reserved:] if reserved>0 else actual[:3]+actual[-1:]
                free = sorted(((s,a) for s,a in zip(scores,actual) if a not in forced),reverse=True)
                expected = set(forced)|{a for _,a in free[:max(0,width-len(set(forced)))]}
                assert expected==set(ids[0,0,i,mask & ~kept[0,0,i]].tolist())
    example = dict(same=71,error=[0,0,.004],extra=[.01,0,.019],saving=dict(A=[.01,.001,.03]))
    assert r.decide(example,78)=='success'
    assert r.decide(example,78,['A'])=='success'
    assert r.decide(dict(example,same=70),78)=='negative'
    assert r.decide(dict(example,error=[0,0,.005]),78)=='inconclusive'
    assert r.decide(dict(example,saving=dict(A=[.01,0,.03])),78,['A'])=='inconclusive'


if __name__=='__main__':
    fixtures()
    print('Fixed and wide priorities, coverage, exact control and decisions passed')
