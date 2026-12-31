"""F470. Distinguish absolute cosine evidence from relative confidence."""
import numpy as np
import torch
from torch import nn
import recsa_permission as prior


VARIANTS = ('Strength','Class','Both')


def weights(evidence):
    remote,near = evidence.T
    return np.where(remote==-2,0.,np.where(near==-2,1.,1./(1.+np.exp((near-remote)/.07))))


def evidence(name,story,ordinary):
    if name=='ordinary':
        return np.stack([ordinary['r'].ravel(),ordinary['l'].ravel()],1)
    ends = story[name+'_ends']
    scores = story[name+'_local']
    recent = np.array([max(scores[a:b],default=-2.) for a,b in zip(ends[:-1],ends[1:])])
    far = story[name+'_remote'][story[name+'_exact']]
    return np.stack((far,recent),1).repeat(2,0).astype('f8')


def design(x,extra,name):
    assert name in ('Base',*VARIANTS)
    return torch.from_numpy(np.column_stack((x,extra)) if name in ('Strength','Both') else x)


def initial(features):
    model = prior.net()
    if features!=16:
        with torch.no_grad():
            layer = nn.Linear(features,32,dtype=torch.double)
            layer.weight.zero_()
            layer.weight[:,:16].copy_(model[0].weight)
            layer.bias.copy_(model[0].bias)
            model[0] = layer
    return model


def objective(output,y,binary):
    if binary:
        a = output.reshape(3,-1)
        # Only the first block has a synthetic interruption.
        loss = torch.nn.functional.softplus(torch.stack((-a[0],a[1],a[2])))
    else:
        u = output.sigmoid()
        loss = -(y[:,0]*(1-u)+y[:,1]*u).log().reshape(3,-1)
    cost = loss.mean(1)
    return cost,torch.dot(cost,cost.new_tensor([.1,.45,.45]))


def fit(x,y,mode,steps=1000):
    avg,sd = prior.standard(x)
    z = (x-avg)/sd
    model = initial(x.size(1))
    with torch.no_grad():
        torch.testing.assert_close(model(z),initial(16)(z[:,:16].contiguous()),rtol=0,atol=1.e-12)
    opt = torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    trace = []
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        losses,error = objective(model(z)[:,0],y,mode in ('Class','Both'))
        error.backward()
        opt.step()
        trace.append(torch.cat((losses.detach(),error.detach().view(1))))
    log = torch.stack(trace).numpy()
    assert np.isfinite(log).all() and log[-1,-1]<log[0,-1]
    return (model.requires_grad_(False),avg,sd),log


def predict(m,x):
    model,avg,sd = m
    return model((x-avg)/sd)[:,0].sigmoid().numpy()


def controls():
    x = np.array([[-2,-2],[-2,.1],[.1,-2],[.1,.1],[.8,.8]])
    np.testing.assert_array_equal(weights(x),[0,0,1,.5,.5])
    y = torch.tensor([[.2,.4],[.9,.1],[.3,.5]],dtype=torch.double)
    z = torch.zeros(3,dtype=torch.double)
    for binary in (False,True):
        loss,value = objective(z,y,binary)
        expected = -np.log([.5,.5,.5] if binary else [.3,.5,.4])
        np.testing.assert_allclose(loss.numpy(),expected)
        np.testing.assert_allclose(float(value),expected@[.1,.45,.45])
