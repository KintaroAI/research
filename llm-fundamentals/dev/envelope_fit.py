"""F463. Supervised training of 28 hard signs read through a frozen language model."""
import gc
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import courier_model as net
import listener_adapter as bridge
from envelope_wire import HARD
from subword_common import Step, cosine, digest, fingerprint, load, write
from subword_countwords import store

BATCH = 256
STEPS = 6144
METHODS = ('JointBit','Random','Soft','MeanBit','Rare','Tail')


def channels(kind):
    if kind in ('JointBit','Random','Soft'):
        return 'Joint'
    return kind


@torch.no_grad()
def features(source,models,writer,x):
    assert x.shape[1]==48 and source in ('Joint','MeanBit')
    lm = models['A' if source=='Joint' else 'B']
    table = torch.empty(len(x),6,256,dtype=torch.half,device=x.device)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for block,part in zip(x.split(1024),table.split(1024),strict=True):
            for i,v in enumerate(block.split(16,dim=1)):
                pooled = net.body('Joint',lm,writer,v[:,:15]) if source=='Joint' else lm.table(v[:,:15]).mean(1)
                part[:,2*i].copy_(pooled)
                part[:,2*i+1].copy_(lm.table(v[:,15]))
    return table


def sign(x):
    # Exact +/-1 on the wire. Treat signs as identity only during differentiation.
    return torch.where(x>=0,1.,-1.)+(x-x.detach())


def normalized(x):
    return F.layer_norm(x.float(),(256,)).flatten(1)


class Reader(nn.Module):
    def __init__(self,kind,scale):
        super().__init__()
        self.kind = kind
        self.literal = kind in ('Rare','Tail')
        if not self.literal:
            self.writer = nn.Sequential(nn.Linear(6*256,512),nn.GELU(),nn.LayerNorm(512),nn.Linear(512,28))
            if kind=='Random':
                self.writer.requires_grad_(False)
        self.readout = nn.Sequential(nn.Linear(512 if self.literal else 28,512),nn.GELU(),nn.Linear(512,512))
        self.scale = scale

    def emit(self,x):
        if self.literal:
            assert x.shape[1:]==(2,)
            return x
        assert x.shape[1:]==(6,256)
        z = self.writer(normalized(x)).float().tanh()
        return z.half() if self.kind=='Soft' else sign(z)

    def receive(self,lm,code,tail):
        assert tail.shape==(len(code),14)
        if self.literal:
            assert code.shape[1]==2
            signal = normalized(lm.table(code))
        else:
            assert code.shape[1]==28
            signal = code.float()
        z = self.readout(signal).float().reshape(len(signal),2,256)
        return torch.cat([F.normalize(z,dim=2)*self.scale,lm.table(tail)],dim=1)


def fresh(kind,lm):
    torch.manual_seed(4634)
    return Reader(kind,16*net.rms(lm.table.weight[:10000])).cuda()


def objective(lm,inputs,targets):
    def train(model,ids):
        x = inputs.index_select(0,ids)
        t = targets.index_select(0,ids)
        code = model.emit(x)
        prefix = model.receive(lm,code,t[:,:14])
        y = t[:,14:]
        return (net.loss(bridge.predict(lm,prefix,y),y),)
    return train


@torch.no_grad()
def codes(model,inputs):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y = torch.cat([model.emit(x) for x in inputs.split(BATCH)])
    if model.kind in HARD:
        assert torch.all(y.abs()==1)
        return y.char().cpu().numpy()
    if model.kind=='Soft':
        assert y.dtype==torch.float16 and torch.isfinite(y).all()
    return y.cpu().numpy()


@torch.no_grad()
def inspect(lm,model,inputs,labels):
    assert len(labels)==len(inputs)==512
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        v = model.emit(inputs)
        def score(z):
            prefix = model.receive(lm,z,labels[:,:14])
            y = labels[:,14:]
            return net.loss(bridge.predict(lm,prefix,y),y).item()/math.log(2.)
        base = score(v)
        return dict(bits=base,saving=score(v.roll(256,0))-base)


def verify_step(kind,lm,bank,labels):
    model = fresh(kind,lm)
    frozen = bridge.state(model.writer) if not model.literal else None
    before = bridge.state(model.readout)
    ids = torch.arange(BATCH,device='cuda')
    step = Step(model,ids,objective(lm,bank,labels))
    trace = step(ids,torch.tensor(.0005,device='cuda'))
    assert torch.isfinite(trace).all() and trace[1]>0 and before!=bridge.state(model.readout)
    if frozen is not None:
        assert (frozen==bridge.state(model.writer))==(kind=='Random')
        if kind!='Random':
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                       for p in model.writer.parameters())
    return model.eval().requires_grad_(False)


def fit(kind,lm,bank,labels,pilot,target,out,verify):
    assert len(bank)==len(labels)==STEPS*BATCH and labels.shape[1]==22
    model = fresh(kind,lm)
    rates = torch.tensor(cosine(STEPS,192,.0005),device='cuda')
    def size(module):
        return sum(p.numel() for p in module.parameters())
    meta = dict(initial=bridge.state(model),features=fingerprint(bank.cpu().numpy()),
                labels=fingerprint(labels.cpu().numpy()),setup=digest(out/'setup.json'),
                writer=0 if model.literal else size(model.writer),reader=size(model.readout),
                changed=sum(p.numel() for p in model.parameters() if p.requires_grad))
    fixed = bridge.state(model.writer) if kind=='Random' else None
    path,record,trace = (out/(kind+ext) for ext in ('.pt','.json','.npz'))
    if verify:
        rec = load(record)
        assert all(rec[k]==v for k,v in meta.items())
        assert rec['weights']==digest(path) and rec['trace']==digest(trace)
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        with np.load(trace) as z:
            np.testing.assert_array_equal(z['rates'],rates.cpu().numpy())
            assert z['values'].shape==(STEPS,2) and np.isfinite(z['values']).all()
    else:
        assert not path.exists()
        indices = torch.arange(len(bank),device='cuda').view(STEPS,BATCH)
        values = torch.empty(STEPS,2,device='cuda')
        step = Step(model,indices[0],objective(lm,bank,labels))
        assert bridge.state(model)==meta['initial']
        pilots = {}
        torch.cuda.synchronize()
        start = time.monotonic()
        for i,batch in enumerate(indices.unbind(),1):
            values[i-1].copy_(step(batch,rates[i-1]))
            if i%512==0:
                assert torch.isfinite(values[i-512:i]).all()
            if i in (1536,STEPS):
                test = pilots[str(i)] = inspect(lm,model,pilot,target)
                assert np.isfinite(list(test.values())).all()
                print(kind,i,'pilot',test)
        torch.cuda.synchronize()
        seconds = time.monotonic()-start
        del step
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,kind,dict(values=values.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        rec = dict(**meta,weights=digest(path),trace=h,seconds=seconds,
                   final=bridge.state(model),pilots=pilots)
        write(record,rec)
    if fixed:
        assert bridge.state(model.writer)==fixed
    assert meta['initial']!=bridge.state(model)==rec['final']
    model.eval().requires_grad_(False)
    assert rec['pilots'][str(STEPS)]==inspect(lm,model,pilot,target)
    return model,rec
