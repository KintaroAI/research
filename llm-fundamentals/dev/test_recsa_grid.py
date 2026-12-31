"""CPU checks for regular anchors, visibility and compact F552 forecasts."""
import numpy as np
import torch
import recsa_gridindex as anchors
import recsa_gridread as read
import recsa_gridscore as score
from recsa_contstory import EQ,COUNT,N


def test_fixed():
    x = np.arange(N+1)%101
    eq = anchors.fixed(x)
    for size in (853,1000,1024,1173):
        pos = anchors.positions(size)
        assert len(pos)==size and min(np.diff(pos))>=13
        assert pos[-1]+24<15744
        assert np.all(np.abs(pos-(24+(np.arange(size)+.5)*15696/size))<1.)
    for n in (900,1200):
        for actual,expected in zip(anchors.inputs([x],'Fixed',[n],None)[0],eq,strict=True):
            EQ(actual,expected)
    pos,key,q = eq
    for j in (0,33,95,127):
        y = x.copy()
        y[16257+j:] = 88
        at,v,z = anchors.fixed(y)
        EQ(at,pos)
        EQ(v,key)
        EQ(z[:j+1],q[:j+1])
    visible = anchors.views(x,'Visible',950)
    hidden = anchors.views(x,'Grid',950,dict(labels=np.arange(101)%7==0))
    EQ(visible[0],hidden[0])
    for full,part in zip(visible[1:],hidden[1:],strict=True):
        EQ(part,np.where(full%7==0,10000,full))


def test_pack():
    torch.manual_seed(5521)
    z = torch.randn((2,4,5,10000)).bfloat16()
    values,guarded = read.forecast(z)
    ids = torch.randint(0,10000,(2,5))
    raw = z[:,0].gather(-1,ids[:,:,None]).float().numpy().transpose(0,2,1)
    before = dict(raw=raw,**{k:values[k][:,:1].numpy() for k in ('normal','peak','top')})
    before['loss'] = (before['normal']-before['raw'])/np.log(2.)
    packed = read.pack(z,ids,values,before)
    cost = read.costs(packed,before)
    expected = -guarded.gather(-1,ids[:,None,:,None].expand(-1,3,-1,-1)).log2()[...,0].numpy()
    np.testing.assert_allclose(cost[:,3:],expected,rtol=0,atol=2.e-11)
    EQ(read.decode(z.view(torch.uint16).numpy()),z.float().numpy())
    assert packed['top'].shape==(2,6,5)


if __name__=='__main__':
    test_fixed()
    test_pack()
    assert score.fixtures()>=5
    print('F552 synthetic placement, visibility, outcome and decision checks passed')
