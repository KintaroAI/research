"""F362. Separate the projections and stop gradients to the shared copier independently."""
import copy
import numpy as np
import torch
from subword_common import Step
import relative_heads as prev
import sibling_tree as net

ARMS=('Split','Private','Isolated')


def schedule(train):
    start=np.random.default_rng(3622).integers(len(train)-63,size=8192*32)
    z=train[start[:,None]+np.arange(64)].copy()
    rng=np.random.default_rng(3623)
    selected=rng.random(z.shape,dtype='f4').argsort(axis=1)[:,:8].copy()
    natural=z.copy()
    np.put_along_axis(z,selected,rng.integers(10000,size=selected.shape,dtype='<u2'),axis=1)
    return np.stack([natural,z],1).reshape(8192,32,128)


class Student(prev.Student):
    def __init__(self,tree,arm):
        super().__init__(tree)
        assert arm in ARMS
        self.arm=arm
        if arm!='Split':self.project=copy.deepcopy(self.key)

    def directions(self,h):
        x=h.detach() if self.arm=='Isolated' else h
        head=self.key if self.arm=='Split' else self.project
        return head(x.float()).reshape(-1,2,128)

    def predict(self,packets):
        return self.at(self.directions(packets),False)

    def losses(self,batch):
        clean,edited=batch[:,:128].reshape(-1,2,64).unbind(1)
        rec,*rest=self.tree.objective(edited.contiguous())
        h=net.branches(self.tree,clean.contiguous())
        keys=self.directions(h)
        forecast=self.at(keys,False)
        reverse=self.at(keys,True)
        with torch.no_grad():
            y=net.targets(net.branches(self.teacher,clean.contiguous()))
        distance=1-(forecast*net.align(y,False)).sum(-1).mean()
        pair=prev.old.contrast(keys if self.arm=='Split' else self.key(h.float()),False)
        extra=prev.binary(forecast,reverse,y,torch.zeros_like(batch[:,0]))
        return prev.old.combine(rec,pair,distance,'Mixed')+extra,rec,pair,distance,*rest,extra


def fresh(folder,arm,repeat):
    torch.manual_seed(3621 if repeat else 3271)
    tree=net.Tree('Mean')
    tree.load_state_dict(torch.load(folder/'Eight.pt',weights_only=True,map_location='cpu'))
    return Student(tree,arm).cuda()


class Update(net.Update):
    def __init__(self,model,batch):
        Step.__init__(self,model,batch,lambda m,x:m.losses(x))


def controls():
    prev.controls()
    x=torch.randn(128,512)
    for arm in ARMS:
        m=Student(torch.nn.Identity(),arm)
        if arm!='Split':
            for a,b in zip(m.key.parameters(),m.project.parameters(),strict=True):
                assert torch.equal(a,b) and a.data_ptr()!=b.data_ptr()
        h=x.clone().requires_grad_()
        m.predict(h)[:,0].sum().backward()
        assert (h.grad is None)==(arm=='Isolated')
        assert (m.key[1].weight.grad is not None)==(arm=='Split')
        if arm!='Split':assert m.project[1].weight.grad.norm()>0
        m.zero_grad(set_to_none=True)
        a=x.clone().requires_grad_()
        prev.old.contrast(m.key(a),False).backward()
        assert a.grad.norm()>0 and m.key[1].weight.grad.norm()>0
        if arm!='Split':assert m.project[1].weight.grad is None
