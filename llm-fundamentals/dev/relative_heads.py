"""F354. Clone the forecast head for independent directions."""
import copy
import torch
import sibling_tree as net
import align_objectives as old
from torch.nn import functional as F
from twoside_loss import binary
from subword_common import Step

ARMS=('Noise','Split')


class Student(net.Student):
    def __init__(self,tree):
        super().__init__(tree)
        self.previous=copy.deepcopy(self.predictor)


    def at(self,keys,reverse):
        past,future=(0,1) if reverse else (1,0)
        y=self.predictor(keys[:,future]+self.direction[0])
        z=self.previous(keys[:,past]+self.direction[1])
        pair=torch.stack((z,y) if reverse else (y,z),dim=1)
        return F.normalize(pair.float().reshape(-1,512),dim=-1)

    def predict(self,packets):
        return self.at(self.key(packets.float()).view(-1,2,128),False)

    def losses(self,batch,arm):
        assert arm in ARMS
        natural,altered=batch[:,:128].reshape(-1,2,64).unbind(1)
        coins=batch[:,128] if arm=='Noise' else torch.zeros_like(batch[:,128])
        rec,*info=self.tree.objective(altered.contiguous())
        h=net.branches(self.tree,natural.contiguous())
        keys=self.key(h.float()).reshape(-1,2,128)
        forward,reverse=(self.at(keys,q) for q in (False,True))
        with torch.no_grad():
            targets=net.targets(net.branches(self.teacher,natural.contiguous()))
        partner=1-(forward*net.align(targets,False)).sum(-1).mean()
        contrast=old.contrast(keys,False)
        extra=binary(forward,reverse,targets,coins)
        return old.combine(rec,contrast,partner,'Mixed')+extra,rec,contrast,partner,*info,extra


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
        torch.manual_seed(3541)
        m=Student(torch.nn.Identity())
        for a,b in zip(m.predictor.parameters(),m.previous.parameters(),strict=True):
            assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
        h=torch.randn(128,512)
        torch.testing.assert_close(m.predict(h),net.Student.predict(m,h))
        with torch.no_grad():
            m.previous[-1].bias.add_(1)
        order=torch.arange(len(h))^1
        for r in (True,False):
            v=m.at(m.key(h).view(-1,2,128),r)
            q=m.predict(h[order])[order] if r else m.predict(h)
            torch.testing.assert_close(q,v)
            for j in [0,1]:
                m.zero_grad(set_to_none=True)
                v[j::2,0].sum().backward(retain_graph=True)
                assert (m.predictor[0].weight.grad.norm()>0)==(j==int(r))
                assert (m.previous[0].weight.grad.norm()>0)==(j!=int(r))
