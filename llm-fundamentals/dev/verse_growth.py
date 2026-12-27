"""F103. Copy on schedule. Read only 33 observed characters to select eligible leaves."""
import torch
import numpy as np

import verse_model as v
from verse_model import P,V


class Gate:
    """The F102 rule with Tiny Shakespeare's full vocabulary, in float32."""
    def __init__(self,bi,tri,limit):
        self.bi,self.tri,self.limit = bi,tri,limit

    def cost(self,x):
        assert x.shape[-1]==P+1
        first = self.bi[x[...,0],x[...,1]]
        rest = self.tri[x[...,:-2],x[...,1:-1],x[...,2:]].sum(-2)
        return (first+rest)/P

    def __call__(self,x):
        costs = self.cost(x)
        gap = (costs[...,0]-costs[...,1]).abs()
        pair = costs.argmin(-1)
        return ((pair[...,None]==torch.arange(4,device=x.device)//2) | (gap[...,None]<=self.limit))

    @classmethod
    def load(cls,out,device):
        state = torch.load(out/'gate.pt',map_location=device,weights_only=True)
        return cls(**state)


def fit_selector(prefix, winners, calibration):
    assert prefix.shape[1] == calibration.shape[1] == P+1
    bi,tri = [],[]
    for j in range(2):
        x = prefix[winners==j].cpu().numpy()
        assert len(x)>0
        bc = np.bincount((x[:,:-1]*V+x[:,1:]).ravel(),minlength=V**2).reshape(V,V)+.5
        bc /= bc.sum(-1,keepdims=True)
        idx = (x[:,:-2]*V + x[:,1:-1])*V + x[:,2:]
        tc = np.bincount(idx.ravel(),minlength=V**3).reshape(V,V,V)+8*bc[None]
        tc /= tc.sum(-1,keepdims=True)
        bi.append(-np.log2(bc))
        tri.append(-np.log2(tc))
    device = prefix.device
    table = Gate(*(torch.tensor(np.stack(q,-1),dtype=torch.float32,device=device) for q in (bi,tri)),0.)
    c = table.cost(calibration)
    table.limit = torch.quantile((c[:,0]-c[:,1]).abs(),.25).item()
    return table


@torch.no_grad()
def calibrate(out, data):
    pair = v.load(out/'split-7500.pt','cuda')
    # Distinct non-overlapping 33-character slices previously shown to this pair.
    with np.load(out/'data.npz') as a:
        starts = a['train'][5000:7500].ravel()
        chosen, used = [], set()
        for i,pos in enumerate(starts):
            if any(k in used for k in range(pos,pos+33)):
                continue
            chosen.append(i)
            used.update(range(pos,pos+33))
            if len(chosen)==4096:
                break
    assert len(chosen)==4096
    x = data['train'][5000:7500].flatten(0,1)[chosen,:33]
    costs = torch.stack([torch.cat([v.errors(net,b).mean(1) for b in x[:3072].split(128)])
                         for net,_ in pair],-1)
    win = costs.argmin(1)
    table = fit_selector(x[:3072],win,x[3072:])
    torch.save(vars(table),out/'gate.pt')
    np.savez(out/'calibrate.npz', starts=starts[chosen], costs=costs.cpu().numpy(), limit=table.limit)
    print('table',win.bincount().tolist(),table.limit)


def grow(out,name,data):
    if name=='gate':
        return calibrate(out,data)
    if name.startswith('solo'):
        group = v.load(out/f'base{name[4:]}-5000.pt','cuda')
        return v.fit(out,name,group,data,5000,10000)
    if name=='split':
        group = v.fork(v.load(out/'base48-5000.pt','cuda'),2932)
        return v.fit(out,name,group,data,5000,7500)
    assert name in ('pair','tree','flat')
    group = v.load(out/'split-7500.pt','cuda')
    if name!='pair':
        group = v.fork(group,2933)
    table = Gate.load(out,'cuda') if name=='tree' else None
    v.fit(out,name,group,data,7500,10000,table)
