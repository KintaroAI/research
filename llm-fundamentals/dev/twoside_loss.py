"""F345. One directional prediction competes against both real neighbors."""
import torch
import numpy as np
from torch.nn import functional as F
from subword_common import Step
import sibling_tree as net
import align_objectives as old


ARMS=('Coin','Ordered')


def decisions():
    return np.random.default_rng(3451).integers(0,2,size=(8192,32),dtype='i8')


def binary(original,reverse,bank,coins):
    # For B, the default embedding requests the preceding piece A.
    # For C, it requests the following piece D. Reversal wants C and B.
    y=bank.detach().float().reshape(-1,4,512)
    delta=torch.stack((y[:,0]-y[:,2],y[:,3]-y[:,1]),1)
    def inner(pred):
        return (pred.float().reshape(-1,4,512)[:,1:3]*delta).sum(2)
    diff=torch.stack((inner(original),-inner(reverse)),2)
    signed=diff*(1-2*coins[:,None,None].float())
    return .1*F.softplus(-signed/.1).mean()


def objective(m,batch,arm):
    assert arm in ARMS
    natural,altered=batch[:,:128].reshape(-1,2,64).unbind(1)
    coins=batch[:,128] if arm=='Coin' else torch.zeros_like(batch[:,128])
    rec,*info=m.tree.objective(altered.contiguous())
    h=net.branches(m.tree,natural.contiguous())
    keys=m.key(h.float()).reshape(-1,2,128)
    def pred(d):
        v=m.predictor((keys+d).reshape(-1,128))
        return F.normalize(v.float(),dim=-1)
    forward=pred(m.direction)
    reverse=pred(m.direction.flip(0))
    with torch.no_grad():
        targets=net.targets(net.branches(m.teacher,natural.contiguous()))
    partner=1-(forward*net.align(targets,False)).sum(-1).mean()
    contrast=old.contrast(keys,False)
    extra=binary(forward,reverse,targets,coins)
    return old.combine(rec,contrast,partner,'Mixed')+extra,rec,contrast,partner,*info,extra


class Update(net.Update):
    def __init__(self,model,batch,arm):
        Step.__init__(self,model,batch,lambda m,x:objective(m,x,arm))


def controls():
    y=torch.eye(512)[:8].reshape(2,4,512).requires_grad_()
    x=y[:,[1,0,3,2]].detach().requires_grad_()
    z=y[:,[1,2,1,2]].detach().requires_grad_()
    c=torch.zeros(2)
    low=binary(x,z,y,c)
    high=binary(z,x,y,c)
    assert low<1e-5 and high>1.
    torch.testing.assert_close(low,binary(z,x,y,c+1))
    torch.testing.assert_close(high,binary(x,z,y,c+1))
    torch.testing.assert_close(binary(x,z,y,torch.arange(2)),.5*(low+high))
    torch.testing.assert_close(binary(x,x,y,c),.5*(low+high))
    high.backward()
    for g in (x.grad,z.grad):
        assert g[:,[0,3]].abs().sum()==0 and (g[:,1:3].norm(dim=-1)>0).all()
    assert y.grad is None
    bits=decisions()
    assert bits.shape==(8192,32) and np.array_equal(bits,decisions())
    assert abs(bits.mean()-.5)<.005 and abs((bits[:-1]==bits[1:]).mean()-.5)<.005
