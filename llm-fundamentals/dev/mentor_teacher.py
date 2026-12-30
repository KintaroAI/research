"""Predict a fixed adjacency teacher with the original F327 learner and data."""
import math
import numpy as np
import torch
from torch.nn import functional as F

from subword_common import Step
import sibling_tree as net

ARMS=('Displaced','Neighbor','Visible')


class Teacher:
    """Immutable tensors. Forward scores have no minibatch dependence."""
    def __init__(self,data,device='cuda'):
        self.idf,self.table,self.linear=[torch.tensor(data[k],device=device,dtype=torch.float32)
                                        for k in ('idf','table','linear')]

    @torch.no_grad()
    def __call__(self,ids):
        with torch.autocast(ids.device.type,enabled=False):
            ids=ids.reshape(-1,16)
            w=self.idf[ids]
            x=(self.table[ids]*w[:,:,None]).sum(1)/w.sum(1,keepdim=True)
            raw=F.linear(x,self.linear)
            return F.normalize(raw-raw.mean(1,keepdim=True),dim=1)*math.sqrt(512)


def pair(y,k):
    assert k in ARMS
    return y if k=='Visible' else net.align(y,k=='Displaced')


def objective(m,batch,t,k):
    natural,altered=batch.unbind(1)
    rec,*detail=m.tree.objective(altered)
    pred=m.predict(net.branches(m.tree,natural))
    target=net.targets(t(natural))
    err=1-(pred*pair(target,k)).sum(-1).mean()
    return rec+err,rec,err,*detail


class Update(Step):
    def __init__(self,m,batch,t,k):
        super().__init__(m,batch,lambda model,s:objective(model,s,t,k))

    def compute(self):
        data=super().compute()
        # Preserve the F327 EMA only for evaluating the earlier teacher.
        self.model.track()
        return data


def controls():
    y=torch.eye(512)[:128]
    for k in ARMS:
        expected=np.arange(128)
        if k!='Visible':expected^=1
        if k=='Displaced':expected=(expected-4)%128
        actual=pair(y,k)
        np.testing.assert_array_equal(actual.argmax(1).numpy(),expected)
        assert actual.sum()==128 and actual.unique(dim=0).shape[0]==128
    assert (pair(y,'Neighbor')*pair(y,'Displaced')).sum()==0
