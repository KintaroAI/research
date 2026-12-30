"""F372. CPU-only training from messages and paired indices."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=('Initial','Displaced','Matched')


def network():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3723)
        return nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,32))


def features(model,x):
    return F.normalize(model(x),dim=-1)


def rates():
    return .00015+.000675*(1+np.cos(np.linspace(0,math.pi,1024)))


def train_loss(model,x,y):
    # Both rows are unordered. y[i] is the matched column of row i.
    a,b=features(model,x).unbind()
    scores=a@b.T/.07
    return (F.cross_entropy(scores,y)+F.cross_entropy(scores.T,y.argsort()))*.5


def fit(x,match,displaced):
    assert x.shape==(256,2,120,512) and match.shape==(256,120)
    model=network()
    opt=torch.optim.AdamW(model.parameters(),weight_decay=.01,foreach=False)
    lr=rates()
    rng=np.random.default_rng(3724)
    log=np.empty((1024,3))
    for i,j in enumerate(np.concatenate([rng.permutation(256) for _ in range(4)])):
        opt.param_groups[0]['lr']=float(lr[i])
        y=(match[j]+1)%120 if displaced else match[j]
        opt.zero_grad(set_to_none=True)
        loss=train_loss(model,x[j],y)
        loss.backward()
        opt.step()
        log[i]=j,lr[i],float(loss.detach())
    assert np.isfinite(log).all()
    return model,log


def messages(children,pilot,evaluation,match):
    assert children.shape==(61440,512) and pilot.shape==(4096,512)
    x=torch.from_numpy(children).float()
    sd,mean=torch.std_mean(x,dim=0,correction=0)
    assert (sd>0).all()
    train=((x-mean)/sd).reshape(256,2,120,512)
    y=torch.from_numpy(match)
    validation=(torch.from_numpy(pilot).float()-mean)/sd
    final=(torch.from_numpy(evaluation).float()-mean)/sd
    arrays=dict(mean=mean.numpy(),sd=sd.numpy())
    for k in ARMS:
        if k=='Initial':
            model=network()
        else:
            model,arrays[k+'-log']=fit(train,y,k=='Displaced')
        for field,param in model.state_dict().items():
            arrays[k+'-'+field]=param.numpy()
        with torch.no_grad():
            arrays[k+'-pilot']=features(model,validation).numpy()
            arrays[k]=features(model,final).numpy()
        print('CPU head',k,'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    assert all(np.isfinite(a).all() for a in arrays.values())
    return arrays
