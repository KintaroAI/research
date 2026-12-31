"""F492 fixtures for window alignment, pairing, costs and decisions."""
import numpy as np
import torch
import recsa_prefix as p


def fixtures():
    row = {k:dict(own=[0,0,.029],dense4k=[.02,.01,.029]) for k in p.PRIMARY}
    assert p.decide(row)['competitive']=='success'
    row['16384']['own'][2] = .03
    assert p.decide(row)['competitive']=='inconclusive'
    row['65536']['dense4k'] = [.03,.02,.04]
    assert p.decide(row)['competitive']=='negative'
    assert p.interval(np.arange(4).reshape(-1,1)*0+1.,True)==[1.]*3
    z = torch.zeros(1,3,8)
    v,k = p.forecast(z,torch.tensor([1,0,7]))
    assert torch.allclose(v,torch.full_like(v,3.)) and k.tolist()==[0,0,0]
    seq = torch.arange(2000000)
    assert [len(p.ends(n)) for n in p.LENGTHS]==[28]*4+[14,7]
    for n in p.LENGTHS:
        index = p.ends(n)
        assert np.all(np.diff(index)>=n)
        for end in index:
            x,y = p.inputs(seq,end,n)
            assert x.shape==(1,n) and torch.equal(y,torch.arange(end-511,end+1))
            assert torch.equal(x[0,-512:]+1,y)
    for i,end in enumerate(p.ends(p.WIDTH)):
        x,y = p.inputs(seq,end,p.WIDTH,True)
        assert x[0,0]==p.WIDTH*(1+((i+14)%28)) and x[0,-4096]==end-4096


if __name__=='__main__':
    fixtures()
    print('Window and donor alignment, price and decision checks passed.')
