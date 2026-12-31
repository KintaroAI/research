"""F491. One final prediction per row, using the original deep tree's compute budget."""
import gc
import time

import numpy as np
import torch
from torch.nn import functional as F

import bitmerge_fit as base
import courier_model as net
import edgelevel_fit as prior
import listener_adapter as bridge
from edgelevel_panel import BATCH,STEPS
from subword_common import Step, cosine, digest, load, write
from subword_countwords import store

RATIOS = dict(Quarter=32,Repeat=32,Eighth=16,Half=64)
FITS = [(k,'Tree'+control) for k in RATIOS for control in ('','Latest','Broken')]+[('Omit','Tree')]


def masks():
    group = {}
    for seed in (4911,4912):
        rng = np.random.Generator(np.random.PCG64(seed))
        perm = np.stack([rng.permutation(128) for _ in range(STEPS)])
        rank = np.argsort(perm,axis=1)
        for name,size in RATIOS.items():
            if (name=='Repeat')==(seed==4912):
                group[name] = np.tile(rank<size,(1,2))
    assert (group['Eighth']<=group['Quarter']).all() and (group['Quarter']<=group['Half']).all()
    assert not np.array_equal(group['Quarter'],group['Repeat'])
    for name,mask in group.items():
        assert np.array_equal(mask[:,:128],mask[:,128:]) and (mask.sum(1)==2*RATIOS[name]).all()
    group['Omit'] = group['Quarter'].copy()
    return group


def mixed(model,x,short):
    assert x.shape[1:]==(4,28) and short.shape==(len(x),)
    recent = x[:,2:]
    older = recent if model.label=='TreeLatest' else x[:,:2]
    if model.label=='TreeBroken':
        older = older.roll(len(x)//2,0)
    parents = torch.stack((model.summary(older),model.summary(recent)),1)
    return model.terminal(torch.where(short[:,None,None],recent,parents))


def objective(lm,bank,y,mask,omit):
    def calculate(model,idx):
        rows = bank.index_select(0,idx)
        short = mask.index_select(0,idx)
        code = mixed(model,rows,short)
        targets = y.index_select(0,idx)
        prefix = model.message.receive(lm,code,targets[:,:14])
        t = targets[:,14:]
        logits = bridge.predict(lm,prefix,t)
        if not omit:
            loss = net.loss(logits,t)
        else:
            values = F.cross_entropy(logits.float().flatten(0,1),t.flatten(),reduction='none')
            loss = (values.view(len(t),-1).mean(1)*(~short)).sum()/192
        return (loss,)
    return calculate


def disposable(name,label,lm,source,x,y,mask):
    layer = prior.fresh(label,source)
    x,y,mask = x[:BATCH],y[:BATCH],mask[:BATCH]
    idx = torch.arange(len(x),device=x.device)
    initial = bridge.state(layer)
    omit = name=='Omit'
    step = Step(layer,idx,objective(lm,x,y,mask,omit))
    assert initial==bridge.state(layer)
    trace = step(idx,torch.tensor(.0005,device=x.device))
    assert torch.isfinite(trace).all() and trace[1]>0 and initial!=bridge.state(layer)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        code = mixed(layer,x,mask)
        short,deep = layer.terminal(x[:,2:]),layer.emit(x,layer.kind=='Broken')
        assert torch.equal(code[mask],short[mask]) and torch.equal(code[~mask],deep[~mask])
        assert not torch.equal(short,deep)
    z = x.float().requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        loss, = objective(lm,z,y,mask,omit)(layer,idx)
    g, = torch.autograd.grad(loss,z)
    assert torch.isfinite(g).all()
    assert g[mask,:2].abs().sum()==0 and bool(g[mask,2:].abs().sum()==0)==omit
    assert g[~mask,2:].abs().sum()>0 and bool(g[~mask,:2].abs().sum()==0)==(label=='TreeLatest')


class Shallow:
    def __init__(self,model):
        self.model = model
        self.message = model.message

    def emit(self,signals):
        return self.model.terminal(signals[:,2:])


def checks(layer,lm,bank,targets):
    return dict(short=base.inspect(Shallow(layer),lm,bank,targets),
                deep=base.inspect(layer,lm,bank,targets))


def practice(out,model,lm,bank,y,pilot,targets,rates,name,mask):
    idx = torch.arange(STEPS*BATCH,device='cuda').view(STEPS,BATCH)
    initial = bridge.state(model)
    step = Step(model,idx[0],objective(lm,bank,y,mask,name=='Omit'))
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
            test = tests[str(n)] = checks(model,lm,pilot,targets)
            print(name+model.label,n,'pilot',test)
            if any(x['saving']<.02 or not np.isfinite(list(x.values())).all() for x in test.values()):
                write(out/'stopped.json',dict(arm=name+model.label,pilots=tests))
                raise RuntimeError('Pilot stop')
    torch.cuda.synchronize()
    return tests,trace,time.monotonic()-start


def fit(name,label,source,lm,bank,y,pilot,targets,out,mask,verify):
    model = prior.fresh(label,source)
    rates = torch.tensor(cosine(STEPS,128,.0005),device='cuda')
    info,path,log = (out/(name+label+v) for v in ('.json','.pt','.npz'))
    assert all(p.requires_grad for p in model.parameters())
    meta = dict(initial=bridge.state(model),setup=digest(out/'setup.json'),schedule=name,
                paid=STEPS*(192 if name=='Omit' else 256),params=sum(p.numel() for p in model.parameters()))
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
        tests,trace,seconds = practice(out,model,lm,bank,y,pilot,targets,rates,name,mask)
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,name+label,dict(trace=trace.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        data = dict(**meta,weights=digest(path),log=h,final=bridge.state(model),pilots=tests,seconds=seconds)
        write(info,data)
    model.eval().requires_grad_(False)
    assert meta['initial']!=bridge.state(model)==data['final']
    assert checks(model,lm,pilot,targets)==data['pilots'][str(STEPS)]
    assert all(x['saving']>=.02 for v in data['pilots'].values() for x in v.values())
    return model,data
