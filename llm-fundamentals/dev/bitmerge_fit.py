"""F469. Reuse one binary operator. Freeze both language models and F440."""
from copy import deepcopy
import gc
import time

import numpy as np
import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend

import courier_model as net
import envelope_fit as env
import envelope_io as io
import listener_adapter as bridge
from bitmerge_panel import STEPS,BATCH
from subword_common import Step, cosine, digest, fingerprint, load, write
from subword_countwords import store

CHUNK = 64
PILOTS = (2048,8192)


class Encoder(nn.Module):
    def __init__(self,kind,leaf):
        super().__init__()
        self.kind = kind
        self.message = deepcopy(leaf).requires_grad_(True)
        if kind=='Fixed':
            self.message.writer.requires_grad_(False)
        if kind=='Direct':
            self.extra = nn.Linear(6*256,512,bias=False)
            nn.init.zeros_(self.extra.weight)
        else:
            self.parent = nn.Sequential(nn.Linear(56,512),nn.GELU(),nn.LayerNorm(512),nn.Linear(512,28))
            nn.init.zeros_(self.parent[-1].weight)
            nn.init.zeros_(self.parent[-1].bias)

    def leaf_codes(self,x):
        assert x.shape[2:]==(6,256)
        # Preserve F463 batch geometry. BF16 matrix products can otherwise
        # cross a sign boundary after flattening the child and batch axes.
        return torch.stack([self.message.emit(v) for v in x.unbind(1)],1)

    def merge(self,children):
        assert children.shape[1:]==(2,28)
        left,right = children.unbind(1)
        if self.kind=='Latest':
            left = right
        z = self.parent(torch.cat((left,right),1).float()).float()+.25*right.float()
        return env.sign(z.tanh())

    def direct(self,x):
        # Split the expanded input layer into two addends so identity is exact.
        old,new = x.unbind(1)
        sequential = self.message.writer
        z = sequential[0](env.normalized(new))+self.extra(env.normalized(old))
        for i in range(1,len(sequential)):
            z = sequential[i](z)
        return env.sign(z.float().tanh())

    def emit(self,x,broken=False):
        assert x.shape[1:]==(2,6,256)
        if self.kind=='Direct':
            return self.direct(x)
        kids = self.leaf_codes(x)
        if broken:
            assert self.kind=='Broken'
            a,b = kids.unbind(1)
            kids = torch.stack((a.roll(len(a)//2,0),b),1)
        return self.merge(kids)


def fresh(kind,leaf):
    torch.manual_seed(4695)
    return Encoder(kind,leaf).cuda().train()


def features(rows,models,writer):
    assert rows.shape[1] in (96,192)
    x = io.numbers(rows.reshape(-1,48))
    bank = env.features('Joint',models,writer,x)
    return bank.reshape(len(rows),-1,6,256)


def cache(ids,models,writer):
    assert ids.shape==(STEPS*BATCH,118)
    host = torch.empty(len(ids),2,6,256,dtype=torch.half)
    for i,dst in enumerate(host.split(CHUNK*BATCH)):
        at = i*CHUNK*BATCH
        z = features(ids[at:at+len(dst),:96],models,writer)
        assert torch.isfinite(z).all()
        dst.copy_(z.cpu())
        if (i+1)%32==0:
            print('Feature batches',i+1)
    return host


def objective(lm,wire,labels):
    def calculate(model,idx):
        pair = wire.index_select(0,idx)
        t = labels.index_select(0,idx)
        code = model.emit(pair,model.kind=='Broken')
        prefix = model.message.receive(lm,code,t[:,:14])
        return (net.loss(bridge.predict(lm,prefix,t[:,14:]),t[:,14:]),)
    return calculate


def check_update(kind,lm,leaf,bank,labels):
    sample = torch.arange(BATCH,device='cuda')
    layer = fresh(kind,leaf)
    before = bridge.state(layer)
    child = bridge.state(layer.message.writer)
    step = Step(layer,sample,objective(lm,bank,labels))
    assert before==bridge.state(layer)
    trace = step(sample,torch.tensor(.0005,device='cuda'))
    assert torch.isfinite(trace).all() and trace[1]>0
    assert before!=bridge.state(layer)
    assert (child==bridge.state(layer.message.writer))==(kind=='Fixed')
    y = bank[:BATCH].float().requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        value = layer.emit(y)
    assert (value.abs()==1).all()
    grad, = torch.autograd.grad(value.sum(),y)
    assert torch.isfinite(grad).all() and grad[:,1].abs().sum()>0
    assert (grad[:,0].abs().sum()==0).item()==(kind=='Latest')
    if kind=='Fixed':
        assert all(p.grad is None and not p.requires_grad for p in layer.message.writer.parameters())


@torch.no_grad()
def inspect(model,lm,bank,target):
    assert len(bank)==len(target)==512
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        code = torch.cat([model.emit(v) for v in bank.split(BATCH)])
        assert (code.abs()==1).all()
        def bits(z):
            before = model.message.receive(lm,z,target[:,:14])
            y = target[:,14:]
            return float(net.loss(bridge.predict(lm,before,y),y).item()/np.log(2.))
        base = bits(code)
        return dict(bits=base,saving=bits(code.roll(256,0))-base)


def practice(out,model,lm,host,y,pilot,targets,rates):
    chunk = CHUNK*BATCH
    wire = host[:chunk].cuda()
    labels = y[:chunk].contiguous().clone()
    indices = torch.arange(chunk,device='cuda').view(CHUNK,BATCH).unbind()
    initial = bridge.state(model)
    step = Step(model,indices[0],objective(lm,wire,labels))
    assert bridge.state(model)==initial
    diagnostics = torch.empty(STEPS,2,device='cuda')
    tests = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i,(features,ids) in enumerate(zip(host.split(chunk),y.split(chunk),strict=True)):
        wire.copy_(features)
        labels.copy_(ids)
        for j,b in enumerate(indices,i*CHUNK):
            diagnostics[j].copy_(step(b,rates[j]))
        n = CHUNK*(i+1)
        if n%512==0:
            assert torch.isfinite(diagnostics[n-512:n]).all()
        if n%2048==0:
            print(model.kind,n,'loss and norm',diagnostics[n-2048:n].mean(0).cpu().tolist())
        if n in PILOTS:
            stats = tests[str(n)] = inspect(model,lm,pilot,targets)
            print(model.kind,n,'pilot',stats)
            if stats['saving']<.02 or not np.isfinite(list(stats.values())).all():
                write(out/'stopped.json',dict(kind=model.kind,pilots=tests))
                raise RuntimeError('Message stop rule')
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    del step
    return tests,diagnostics,seconds


def fit(kind,leaf,lm,host,y,pilot,targets,out,verify):
    model = fresh(kind,leaf)
    rates = torch.tensor(cosine(STEPS,256,.0005),device='cuda')
    paths = (out/(kind+v) for v in ('.json','.pt','.npz'))
    info,path,log = paths
    fixed = bridge.state(leaf.writer)
    meta = dict(initial=bridge.state(model),setup=digest(out/'setup.json'),
                params=sum(p.numel() for p in model.parameters()),
                learned=sum(p.numel() for p in model.parameters() if p.requires_grad))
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
        tests,trace,seconds = practice(out,model,lm,host,y,pilot,targets,rates)
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,kind,dict(trace=trace.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        data = dict(**meta,weights=digest(path),log=h,final=bridge.state(model),
                    pilots=tests,seconds=seconds)
        write(info,data)
    model.eval().requires_grad_(False)
    assert (fixed==bridge.state(model.message.writer))==(kind=='Fixed')
    assert meta['initial']!=bridge.state(model)==data['final']
    assert inspect(model,lm,pilot,targets)==data['pilots'][str(STEPS)]
    assert all(v['saving']>=.02 for v in data['pilots'].values())
    return model,data
