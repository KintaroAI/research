"""F340. Two specialized projections, one stored message."""
import copy
import torch
import sibling_tree as net
import align_objectives as aligned
from subword_common import Step

ARMS=('Fork','Detach')


class Student(net.Student):
    def __init__(self,tree):
        super().__init__(tree)
        self.second=copy.deepcopy(self.key)

    def predict(self,packets):
        z=self.second(packets.float()).reshape(-1,2,128)
        y=self.predictor((z+self.direction).reshape(-1,128))
        return torch.nn.functional.normalize(y.float(),dim=-1)

    def parts(self,packets,bank,arm):
        assert arm in ARMS
        pred=self.predict(packets.detach() if arm=='Detach' else packets)
        anticipate=1-(pred*net.align(bank,False)).sum(-1).mean()
        return aligned.contrast(self.key(packets.float()),False),anticipate

    def losses(self,batch,arm):
        natural,altered=batch.unbind(1)
        rec,*diagnostics=self.tree.objective(altered)
        visible=net.branches(self.tree,natural)
        with torch.no_grad():bank=net.targets(net.branches(self.teacher,natural))
        match,pred=self.parts(visible,bank,arm)
        return aligned.combine(rec,match,pred,'Mixed'),rec,match,pred,*diagnostics


def fresh(directory):
    torch.manual_seed(3271)
    tree=net.Tree('Mean')
    tree.load_state_dict(torch.load(directory/'Eight.pt',weights_only=True,map_location='cpu'))
    return Student(tree).cuda()


class Update(net.Update):
    def __init__(self,model,batch,arm):
        Step.__init__(self,model,batch,lambda m,x:m.losses(x,arm))


def controls():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(340)
        m=Student(torch.nn.Identity())
        for a,b in zip(m.key.parameters(),m.second.parameters(),strict=True):
            assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
        h=torch.randn(128,512,requires_grad=True)
        bank=net.targets(torch.randn_like(h))
        torch.testing.assert_close(m.predict(h),net.Student.predict(m,h),rtol=0,atol=0)
        for k in ARMS:
            match,forecast=m.parts(h,bank,k)
            for f,active in ((match,(True,True,False,False)),(forecast,(k=='Fork',False,True,True))):
                g=torch.autograd.grad(f,(h,m.key[1].weight,m.second[1].weight,m.direction),allow_unused=True)
                assert tuple(t is not None and t.norm().item()>0 for t in g)==active
