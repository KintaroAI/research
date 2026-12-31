"""F465. Gate conditional forecasts using only summary statistics of the two views."""
import numpy as np
import torch
from torch import nn

WEIGHTS = {'Ten':.10,'One':.01,'Half':.50}
LIMIT = -np.expm1(-np.log(2)*.04)


def net():
    torch.manual_seed(4651)
    m = nn.Sequential(nn.Linear(16,32,dtype=torch.double),nn.Tanh(),nn.Linear(32,1,dtype=torch.double))
    nn.init.constant_(m[2].bias,-2.)
    return m


def explain(a,b,w,flag):
    """No target IDs are available here."""
    stats = []
    def within(x):
        p = x[:,flag]
        mass = p.sum(1,keepdims=True)
        p = p/mass
        top,two = torch.topk(p,2,dim=1).values.T
        stats.extend([top,top-two,-(p*p.log()).sum(1)/np.log(p.size(1)),(p*p).sum(1),mass[:,0].log()])
        return p,mass
    p,m = within(a)
    q,_ = within(b)
    left,right = p.argmax(1,keepdim=True),q.argmax(1,keepdim=True)
    stats.extend([p.gather(1,right)[:,0],q.gather(1,left)[:,0],(p*q).sum(1),
                  abs(p-q).sum(1)*.5,(left==right)[:,0].double(),w])
    alternative = a.clone()
    alternative[:,flag] = q*m
    return torch.stack(stats,1),alternative


def endpoints(a,c,w):
    def weight(value):
        return (1-value[:,None])*a+value[:,None]*c
    return weight(w.clamp(max=LIMIT)),weight(w)


def train(x,y,prior,steps=1000):
    assert len(x)%3==0 and x.device.type=='cpu'
    model = net()
    start = model[0].weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    weights = x.new_tensor([prior,(1-prior)*.5,(1-prior)*.5])
    history = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        u = model(x)[:,0].sigmoid()
        likelihood = y[:,0]*(1-u)+y[:,1]*u
        cost = -likelihood.log().reshape(3,-1).mean(1)
        obj = torch.dot(weights,cost)
        obj.backward()
        opt.step()
        history.append(torch.cat((cost.detach(),obj.detach().view(1))))
    trace = torch.stack(history)
    assert torch.isfinite(trace).all() and not torch.equal(model[0].weight,start)
    assert trace[-1,-1]<=trace[0,-1]
    return model.requires_grad_(False),trace.numpy()


def standard(x):
    avg,sd = x.mean(0),x.std(0,correction=0).clamp_min(1e-6)
    return avg,sd


def variants(w,g):
    """Interpolate the permissions, holding the underlying evidence fixed."""
    low = w.clamp(max=LIMIT)
    return low+g*(w-low)


def verdict(a,b,stable,strict,first):
    gate = stable and a[0]<=.002 and b[0]<=.05 and strict[0]>=.25 and first[0]>=20
    bound = a[2]<=.002 and b[2]<=.05 and strict[1]>0 and first[1]>0
    return gate,bound


def decide(summary,normal,advantage):
    keep = all(10*row['strict']>=9*row['reference'] for row in summary.values())
    gap = summary['Gap4096']
    lead = summary['Lead4096']
    point,confidence = verdict(normal['overall'],normal['names'],keep,gap['gain'],gap['extra'])
    def tag(ok,ci):
        return 'negative' if not ok else 'success' if ci else 'inconclusive'
    return dict(primary=tag(point and lead['gain'][0]>=-.05,confidence and lead['gain'][1]>=-.05),
                personal=tag(advantage[0]>=.005,advantage[1]>0))
