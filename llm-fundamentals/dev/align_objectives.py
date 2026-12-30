"""F332. Contrast left and right child keys. Keep a separate branch prediction term."""
import numpy as np
import torch
from torch.nn import functional as F

import sibling_tree as net
from subword_common import Step

ARMS=('Unpaired','Paired','Mixed')


def contrast(key,displace):
    with torch.autocast(key.device.type,enabled=False):
        x=F.normalize(key.float().reshape(-1,2,128),dim=2)
        a,b=x.unbind(1)
        if displace:b=torch.roll(b,2,0)
        y=a@b.T/.1
        target=torch.arange(len(y),device=y.device)
        return (F.cross_entropy(y,target)+F.cross_entropy(y.T,target))*.5


def combine(rec,match,predict,arm):
    assert arm in ARMS
    return rec+.1*match+(1. if arm=='Mixed' else 0.)*predict


def objective(model,batch,arm):
    natural,altered=batch.unbind(1)
    rec,*detail=model.tree.objective(altered)
    z=model.key(net.branches(model.tree,natural).float()).reshape(-1,2,128)
    pred=model.predictor((z+model.direction).reshape(-1,128))
    with torch.no_grad():
        bank=net.targets(net.branches(model.teacher,natural))
    pair=1-(F.normalize(pred.float(),dim=-1)*net.align(bank,False)).sum(-1).mean()
    match=contrast(z,arm=='Unpaired')
    return combine(rec,match,pair,arm),rec,match,pair,*detail


class Update(Step):
    def __init__(self,model,batch,arm):
        super().__init__(model,batch,lambda m,x:objective(m,x,arm))

    def compute(self):
        out=super().compute()
        self.model.track()
        return out


def controls():
    x=torch.eye(128)[:64]
    z=torch.stack((x,x),1).requires_grad_()
    good=contrast(z,False)
    assert good<.004 and contrast(z,True)>9.99
    shifted=torch.stack((x,x.roll(-2,0)),1)
    assert contrast(shifted,True)<.004 and contrast(shifted,False)>9.99
    np.testing.assert_allclose(contrast(torch.ones_like(z),False).item(),np.log(64),atol=2e-6)
    good.backward()
    assert (z.grad.norm(dim=2)>0).all()
    assert combine(2.,10.,3.,'Paired')==3. and combine(2.,10.,3.,'Mixed')==6.
