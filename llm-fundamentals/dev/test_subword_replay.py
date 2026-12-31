"""F496. Decision fixtures and CPU equivalence at aligned and irregular positions."""
import numpy as np
import torch
import subword_policy as p
import subword_ranking as r


def fixtures():
    order = list(p.METHODS)
    scores = {name:np.arange(16)*0+i for i,name in enumerate(order)}
    sample = np.arange(16)[None]
    assert r.order(order,scores,sample)['pairs']==[10,10.,10.]
    assert r.order(order[::-1],scores,sample)['decision']=='negative'
    assert r.guard([0,0,.02],[0,0,0])=='inconclusive'
    assert r.guard([0,0,0],[.005,0,.005])=='negative'
    assert r.guard([0,0,0],[.003,0,.004])=='success'
    torch.manual_seed(4960)
    data = torch.randn(1,1,1024,3,64)
    pos = torch.tensor([0,1,127,128,255,512,733,1023])
    for tied in (False,True):
        if tied:
            data[:,:,:,1].zero_()
        actual = {k:p.attention(*data.unbind(-2),k,pos) for k in p.ALL}
        for i,(_,row,_) in enumerate(p.cpu.rows(data[0,0].numpy(),pos.numpy(),p.ALL)):
            for k in p.ALL:
                np.testing.assert_allclose(row[k]['output'],actual[k][0,0,i],rtol=0,atol=3.e-6)


if __name__=='__main__':
    fixtures()
    print('Causal boundaries, tied keys, independent replay and decisions passed.')
