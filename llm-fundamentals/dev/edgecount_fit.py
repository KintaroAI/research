"""F507. Two scalar child sizes at one shared parent, without changing the packet."""
import gc
import time

import numpy as np
import torch
from torch import nn

import bitmerge_fit as base
import courier_model as net
import edgelevel_fit as prior
import edgepractice_fit as practice501
import edgemix_fit as mixed
import listener_adapter as bridge
from edgelevel_panel import BATCH,STEPS
from edgepractice_fit import FITS,NAMES,schedule
from subword_common import Step,cosine,digest,load,write
from subword_countwords import store

# Codes subtract one from the two passage counts.
CODES = dict(Short=(0,0),Right=(0,1),Left=(1,0),Deep=(1,1))


def counts(depth,shape):
    assert shape in NAMES
    a,b = depth==4,depth>=3
    return torch.stack((a,b) if shape=='Right' else (b,a),1).float()


class Merge(prior.Merge):
    def __init__(self,label,source):
        super().__init__(label,source)
        assert not self.direct
        self.size = nn.Linear(2,512,bias=False)
        nn.init.zeros_(self.size.weight)

    def hidden(self,pair,code):
        if isinstance(code,str):
            code = torch.tensor(CODES[code],device=pair.device,dtype=torch.float32).expand(len(pair),2)
        assert code.shape==(len(pair),2)
        return self.parent[0](pair.float().flatten(1))+self.size(code)

    def values(self,pair,code=None):
        # All intermediate merges join two leaves and so add exactly zero.
        if code is None:
            return super().values(pair)
        _,act,norm,last = self.parent
        residual = prior.env.sign(pair[:,1].float())
        return (last(norm(act(self.hidden(pair,code)))).float()+.25*residual).tanh()

    def terminal(self,pair,code=None):
        return prior.env.sign(self.values(pair,code))

    def emit(self,leaves,broken=False):
        earlier,recent = leaves[:,:2],leaves[:,2:]
        if self.label=='TreeLatest':
            earlier = recent
        if broken:
            assert self.label=='TreeBroken'
            earlier = earlier.roll(len(leaves)//2,0)
        children = torch.stack((self.summary(earlier),self.summary(recent)),1)
        return self.terminal(children,'Deep')


def fresh(label,source):
    torch.manual_seed(4873)
    return Merge(label,source).cuda().train()


def route(model,x,n,shape):
    recent,older = x[:,2:],x[:,:2]
    single = older[:,1]
    if model.label=='TreeLatest':
        older,single = recent,recent[:,0]
    elif model.label=='TreeBroken':
        older = older.roll(len(x)//2,0)
        single = older[:,1]
    triple = (n==3)[:,None,None]
    if shape=='Left':
        older = torch.where(triple,torch.stack((single,recent[:,0]),1),older)
    first,second = model.summary(older),model.summary(recent)
    if shape=='Left':
        second = torch.where(triple[:,0],recent[:,1],second)
    else:
        first = torch.where(triple[:,0],single,first)
    selected = torch.where((n==2)[:,None,None],recent,torch.stack((first,second),1))
    return model.terminal(selected,counts(n,shape))


class Three:
    def __init__(self,model,shape,code=None):
        self.model,self.shape,self.message = model,shape,model.message
        self.code = code or shape

    def emit(self,x):
        b,c,d = x[:,1:].unbind(1)
        if self.model.label=='TreeLatest':
            b = c
        if self.shape=='Right':
            left,right = b,self.model.summary(torch.stack((c,d),1))
        else:
            left,right = self.model.summary(torch.stack((b,c),1)),d
        return self.model.terminal(torch.stack((left,right),1),self.code)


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
    layer = fresh(kind,source)
    original = prior.fresh(kind,source)
    x,y,n = x[:BATCH],y[:BATCH],depth[:BATCH]
    idx = torch.arange(len(x),device=x.device)
    assert layer.size.weight.count_nonzero()==0
    assert sum(p.numel() for p in layer.parameters())==323100
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        assert torch.equal(route(layer,x,n,name),practice501.route(original,x,n,name))
    initial = bridge.state(layer)
    step = Step(layer,idx,objective(lm,x,y,n,name))
    assert bridge.state(layer)==initial
    update = step(idx,torch.tensor(.0005,device=x.device))
    assert torch.isfinite(update).all() and update[1]>0 and bridge.state(layer)!=initial
    assert (layer.size.weight.abs().sum(0)>0).all()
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
    grad,columns = torch.autograd.grad(loss,(z,layer.size.weight))
    assert torch.isfinite(grad).all() and torch.isfinite(columns).all()
    assert (columns.abs().sum(0)>0).all() and not torch.equal(columns[:,0],columns[:,1])
    for j in (2,3,4):
        visible = 2 if kind=='TreeLatest' else j
        g = grad[n==j].abs().sum((0,2))
        assert (g[4-visible:]>0).all() and g[:4-visible].sum()==0
    with torch.no_grad():
        one = layer.hidden(x[:,:2],'Short')
        for j,v in enumerate(['Left','Right']):
            diff = layer.hidden(x[:,:2],v)-one
            torch.testing.assert_close(diff,layer.size.weight[:,j].expand_as(diff),rtol=1e-4,atol=1e-6)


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
    model = fresh(label,source)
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
