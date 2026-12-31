"""F544. Controls independent of a CUDA device or specific archive."""
import torch
from recsa_pointer_model import Head, schedule
from recsa_pointer_eval import decide


def tests():
    torch.manual_seed(0)
    model=Head(True)
    h=torch.randn(3,4,256)
    ent=torch.randn(3,4)
    cos=torch.randn(3,2)
    table=torch.randn(10001,256)
    table[-1].zero_()
    records=torch.arange(256).view(1,2,128).expand(3,-1,-1)
    last=torch.tensor([10,127,128,255])[None].expand(3,-1)
    with torch.no_grad():
        model.gate[2].weight.normal_()
        model.bonus.copy_(torch.tensor([2.,1.]))
        g,x=model(table,h,ent,last,records,cos)
        y,z=model(table,h,ent,last,records.flip(1),cos.flip(1))
        torch.testing.assert_close(g,y)
        torch.testing.assert_close(x,torch.roll(z,128,-1),rtol=1e-5,atol=1e-7)
        torch.testing.assert_close(x.sum(-1),torch.ones_like(g))
        model.k.weight.zero_()
        model.bonus.copy_(torch.tensor([0.,20.]))
        _,x=model(table,h,ent,last,records,cos)
        assert (x[:,0,11]>.99999).all() and (x[:,2,129]>.99999).all()
        assert (x[:,[1,3]]==1/256).all()
        _,flat=Head(False)(table,h,ent,last,records,cos)
        assert (flat==1/256).all()
    assert schedule(256)==.001 and abs(schedule(8192)-.0001)<1e-10
    m={k:[.01,.005] for k in ('present','balanced','Count','Wrong')}
    m['missing']=[-.003,-.003]
    assert decide(m,.60)=='success' and decide(m,.59999)=='negative'
    m['missing'][1]=-.0031
    assert decide(m,.61)=='inconclusive'
    m['Count'][0]=.0029
    assert decide(m,1)=='negative'
    m['Count']=[.003,.002]
    m['missing']=[-.002,-.003]
    m['balanced'][1]=0.
    assert decide(m,1)=='inconclusive'
    m['missing'][0]=-.0031
    assert decide(m,1)=='negative'


if __name__=='__main__':
    tests()
    print('Copy and sentinel, gate symmetry, normalization, schedule and outcome checks passed.')
