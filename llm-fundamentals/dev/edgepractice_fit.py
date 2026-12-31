"""F501. Replace half the short forecasts while keeping every deep case."""
import gc
import time

import numpy as np
import torch

import bitmerge_fit as base
import courier_model as net
import edgelevel_fit as prior
import edgemix_fit as mixed
import listener_adapter as bridge
from edgelevel_panel import BATCH,STEPS
from subword_common import Step,cosine,digest,fingerprint,load,write
from subword_countwords import store

NAMES = ('Right','Left')
FITS = [(name,kind) for name in NAMES for kind in ('Tree','TreeLatest','TreeBroken')]


def schedule(hashes):
    old = mixed.masks()
    assert all(fingerprint(v)==hashes[k] for k,v in old.items())
    counts = (4-old['Quarter'].astype('u1')-old['Eighth'].astype('u1'))
    assert np.array_equal(counts[:,:128],counts[:,128:])
    for n,quota in [(2,32),(3,32),(4,192)]:
        assert ((counts==n).sum(1)==quota).all()
    return counts


def route(model,x,n,shape):
    """One final call per case. Evaluate two earlier merges, retaining only active paths."""
    assert x.shape[1:]==(4,28) and n.shape==(len(x),) and shape in NAMES
    recent = x[:,2:]
    older = x[:,:2]
    single = older[:,1]
    if model.label=='TreeLatest':
        older,single = recent,recent[:,0]
    elif model.label=='TreeBroken':
        older = older.roll(len(x)//2,0)
        single = older[:,1]
    triple = (n==3)[:,None,None]
    if shape=='Left':
        bc = torch.stack((single,recent[:,0]),1)
        older = torch.where(triple,bc,older)
    first = model.summary(older)
    second = model.summary(recent)
    if shape=='Left':
        second = torch.where(triple[:,0],recent[:,1],second)
    else:
        first = torch.where(triple[:,0],single,first)
    parents = torch.stack((first,second),1)
    return model.terminal(torch.where((n==2)[:,None,None],recent,parents))


class Three:
    """A single grouping for pilot checks. Broken receives intact inputs at inference."""
    def __init__(self,model,shape):
        self.model,self.shape,self.message = model,shape,model.message

    def emit(self,x):
        b,c,d = x[:,1:].unbind(1)
        if self.model.label=='TreeLatest':
            b = c
        if self.shape=='Right':
            left,right = b,self.model.summary(torch.stack((c,d),1))
        else:
            left,right = self.model.summary(torch.stack((b,c),1)),d
        return self.model.terminal(torch.stack((left,right),1))


def objective(lm,bank,y,depth,shape):
    def loss(layer,idx):
        chosen = depth.index_select(0,idx)
        code = route(layer,bank.index_select(0,idx),chosen,shape)
        targets = y.index_select(0,idx)
        prefix = layer.message.receive(lm,code,targets[:,:14])
        answer = targets[:,14:]
        return (net.loss(bridge.predict(lm,prefix,answer),answer),)
    return loss


def disposable(name,kind,lm,source,x,y,depth):
    layer = prior.fresh(kind,source)
    x,y,n = x[:BATCH],y[:BATCH],depth[:BATCH]
    idx = torch.arange(len(x),device=x.device)
    initial = bridge.state(layer)
    step = Step(layer,idx,objective(lm,x,y,n,name))
    assert bridge.state(layer)==initial
    update = step(idx,torch.tensor(.0005,device=x.device))
    assert torch.isfinite(update).all() and update[1]>0 and bridge.state(layer)!=initial
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        code = route(layer,x,n,name)
        test = x.clone()
        if kind=='TreeBroken':
            test[:,:2] = x[:,:2].roll(BATCH//2,0)
        expected = [layer.terminal(x[:,2:]),Three(layer,name).emit(test),layer.emit(test)]
        for j,v in enumerate(expected,2):
            assert torch.equal(code[n==j],v[n==j])
    z = x.float().requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss, = objective(lm,z,y,n,name)(layer,idx)
    grad, = torch.autograd.grad(loss,z)
    assert torch.isfinite(grad).all()
    for j in (2,3,4):
        visible = 2 if kind=='TreeLatest' else j
        g = grad[n==j].abs().sum((0,2))
        assert (g[4-visible:]>0).all() and g[:4-visible].sum()==0


def pilot_test(layer,name,lm,bank,targets):
    return dict(**mixed.checks(layer,lm,bank,targets),
                three=base.inspect(Three(layer,name),lm,bank,targets))


def practice(out,model,lm,bank,y,pilot,targets,rates,name,depth):
    idx = torch.arange(STEPS*BATCH,device='cuda').view(STEPS,BATCH)
    initial = bridge.state(model)
    step = Step(model,idx[0],objective(lm,bank,y,depth,name))
    assert bridge.state(model)==initial
    trace = torch.empty(STEPS,2,device='cuda')
    tests = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i,sample in enumerate(idx):
        trace[i].copy_(step(sample,rates[i]))
        n = i+1
        if n%512==0:
            assert torch.isfinite(trace[n-512:n]).all()
        if n in (1024,4096):
            test = tests[str(n)] = pilot_test(model,name,lm,pilot,targets)
            print(name+model.label,n,'pilot',test)
            if any(x['saving']<.02 or not np.isfinite(list(x.values())).all() for x in test.values()):
                write(out/'stopped.json',dict(arm=name+model.label,pilots=tests))
                raise RuntimeError('Pilot stop')
    torch.cuda.synchronize()
    return tests,trace,time.monotonic()-start


def fit(name,label,source,lm,bank,y,pilot,targets,out,depth,verify):
    model = prior.fresh(label,source)
    rates = torch.tensor(cosine(STEPS,128,.0005),device='cuda')
    info,path,log = (out/(name+label+v) for v in ('.json','.pt','.npz'))
    assert all(p.requires_grad for p in model.parameters())
    meta = dict(initial=bridge.state(model),setup=digest(out/'setup.json'),group=name,
                paid=STEPS*BATCH,params=sum(p.numel() for p in model.parameters()))
    if verify:
        data = load(info)
        assert all(data[k]==v for k,v in meta.items())
        assert digest(path)==data['weights'] and digest(log)==data['log']
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        with np.load(log) as z:
            np.testing.assert_array_equal(z['rates'],rates.cpu().numpy())
            assert np.isfinite(z['trace']).all() and z['trace'].shape==(STEPS,2)
    else:
        assert not path.exists()
        tests,trace,seconds = practice(out,model,lm,bank,y,pilot,targets,rates,name,depth)
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,name+label,dict(trace=trace.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        data = dict(**meta,weights=digest(path),log=h,final=bridge.state(model),pilots=tests,seconds=seconds)
        write(info,data)
    model.eval().requires_grad_(False)
    assert meta['initial']!=bridge.state(model)==data['final']
    assert pilot_test(model,name,lm,pilot,targets)==data['pilots'][str(STEPS)]
    assert all(x['saving']>=.02 for v in data['pilots'].values() for x in v.values())
    return model,data
