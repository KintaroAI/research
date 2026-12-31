"""F453. Practice count is the only intervention applied to a forecast adapter."""
from copy import deepcopy
import gc
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import courier_model as net
import listener_adapter as bridge
from rehearse_score import PRACTICE, LENGTHS
from subword_common import Step, cosine, digest, fingerprint, load, write
from subword_countwords import store

BATCH = 256
CHUNK = 64
STEPS = 4096
CHECKPOINTS = (1024,4096)


def each_mask(key,n,device):
    choices = torch.tensor(LENGTHS[key],device=device)
    ids = choices[torch.arange(n,device=device)%len(choices)]
    return (ids[:,None]==torch.tensor([1,2,4],device=device)).float()


def encoding(adapter,messages):
    flat = messages.flatten(0,1)
    return adapter(flat).reshape(len(messages),8,256)


def objective(lm,wires,targets,key):
    mask = each_mask(key,BATCH,wires.device)
    def measure(adapter,indices):
        prefix = encoding(adapter,wires.index_select(0,indices))
        y = targets.index_select(0,indices)
        costs = []
        for count in (1,2,4):
            logits = bridge.predict(lm,prefix[:,-count*2:],y)
            loss = F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction='none')
            costs.append(loss.reshape_as(y).mean(1))
        rows = torch.stack(costs,1)
        return (rows*mask).sum(1).mean(),*rows.mean(0).unbind()
    return measure


def fresh(adapter):
    return deepcopy(adapter).train().requires_grad_(True)


def gradient_checks(lm,adapter,bank,y):
    ids = torch.arange(BATCH,device='cuda')
    x = bank[:BATCH].float().requires_grad_()
    captured = []
    for key in PRACTICE:
        layer = fresh(adapter)
        weights = each_mask(key,BATCH,x.device)
        assert torch.equal(weights.sum(1),torch.ones_like(weights[:,0]))
        expected = torch.tensor(LENGTHS[key],device=x.device).repeat(BATCH//len(LENGTHS[key]))
        assert torch.equal(weights@torch.tensor([1.,2.,4.],device=x.device),expected.float())
        loss = objective(lm,x,y,key)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            value = loss(layer,ids)[0]
        gradient, = torch.autograd.grad(value,x)
        assert torch.isfinite(gradient).all()
        active = gradient.abs().sum((2,3))>0
        assert torch.equal(active,torch.arange(4,0,-1,device=x.device)[None,:]<=expected[:,None])
        # Capture on a separate disposable adapter with no earlier default-stream graph.
        del value,loss,layer
        layer = fresh(adapter)
        step = Step(layer,ids,objective(lm,bank,y,key))
        captured.append(step)
        assert bridge.state(layer)==bridge.state(adapter)
        trace = step(ids,torch.tensor(.0002,device='cuda'))
        assert torch.isfinite(trace).all() and bridge.state(layer)!=bridge.state(adapter)
        del step,layer


@torch.no_grad()
def inspect(key,adapter,lm,messages,y):
    assert len(messages)==len(y)==512 and y.size(1)==8
    stats = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        prefix = encoding(adapter,messages)
        for n in LENGTHS[key]:
            def bits(inp):
                return net.loss(bridge.predict(lm,inp[:,-2*n:],y),y).item()/np.log(2.)
            value = bits(prefix)
            stats[str(n)] = dict(bits=value,saving=bits(prefix.roll(256,0))-value)
    return stats


def passed(stats):
    return all(np.isfinite(t['bits']) and np.isfinite(t['saving']) and t['saving']>=.02
               for arm in stats.values() for t in arm.values())


def rotate(i):
    return PRACTICE[i%4:]+PRACTICE[:i%4]


def practice(out,method,layers,lm,train,y,pilot,target,rates,trace):
    assert train.shape==(STEPS*BATCH,4,2,256) and train.dtype==torch.half
    assert y.shape==(len(train),8) and len(train)%(CHUNK*BATCH)==0
    batches = torch.arange(CHUNK*BATCH,device='cuda').view(CHUNK,BATCH).unbind()
    examples = train.split(CHUNK*BATCH)
    targets = y.split(CHUNK*BATCH)
    bank = examples[0].cuda()
    ids = targets[0].contiguous().clone()
    init = {k:bridge.state(v) for k,v in layers.items()}
    steps = {k:Step(v,batches[0],objective(lm,bank,ids,k)) for k,v in layers.items()}
    assert init=={k:bridge.state(v) for k,v in layers.items()} and len(set(init.values()))==1
    seconds = {k:0. for k in PRACTICE}
    pilots = {k:{} for k in PRACTICE}
    for i,(messages,labels) in enumerate(zip(examples,targets,strict=True)):
        bank.copy_(messages)
        ids.copy_(labels)
        offset = CHUNK*i
        end = offset+CHUNK
        torch.cuda.synchronize()
        for key in rotate(i):
            start = time.monotonic()
            for j,batch in enumerate(batches,offset):
                trace[key][j].copy_(steps[key](batch,rates[j]))
            torch.cuda.synchronize()
            seconds[key] += time.monotonic()-start
        if end%512==0:
            assert all(torch.isfinite(v[end-512:end]).all() for v in trace.values())
            print(method,end,'loss and norm by schedule',
                  {k:v[end-512:end,:2].mean(0).cpu().tolist() for k,v in trace.items()})
        if end in CHECKPOINTS:
            window = {}
            for k,layer in layers.items():
                window[k] = pilots[k][str(end)] = inspect(k,layer,lm,pilot,target)
            print(method,end,'pilot',window)
            if not passed(window):
                write(out/'stopped.json',dict(method=method,step=end,pilots=window))
                raise RuntimeError('Message gate failed')
    del steps
    return seconds,pilots


def fit(out,verify,method,adapter,lm,train,y,pilot,target):
    layers = {k:fresh(adapter) for k in PRACTICE}
    rates = torch.tensor(cosine(STEPS,128,.0002),device='cuda')
    trace = {k:torch.empty(STEPS,5,device='cuda') for k in PRACTICE}
    head = dict(initial=bridge.state(adapter),steps=STEPS,setup=digest(out/'setup.json'),
                messages=fingerprint(train.numpy()),targets=fingerprint(y.cpu().numpy()),
                parameters=sum(p.numel() for p in adapter.parameters()))
    if not verify:
        seconds,pilots = practice(out,method,layers,lm,train,y,pilot,target,rates,trace)
        gc.collect()
    records = {}
    for k,v in layers.items():
        name = method+k
        path,meta,log = (out/(name+ext) for ext in ('.pt','.json','.npz'))
        if verify:
            rec = load(meta)
            assert head=={field:rec[field] for field in head}
            assert digest(path)==rec['weights'] and digest(log)==rec['log']
            v.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            with np.load(log) as data:
                np.testing.assert_array_equal(rates.cpu().numpy(),data['rates'])
                assert np.isfinite(data['trace']).all() and data['trace'].shape==(STEPS,5)
        else:
            assert not path.exists()
            v.zero_grad(set_to_none=True)
            torch.save(v.state_dict(),path)
            h = store(out,name,dict(trace=trace[k].cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
            rec = dict(**head,seconds=seconds[k],pilots=pilots[k],final=bridge.state(v),
                       weights=digest(path),log=h)
            write(meta,rec)
        v.eval().requires_grad_(False)
        assert passed(rec['pilots']) and inspect(k,v,lm,pilot,target)==rec['pilots'][str(STEPS)]
        assert head['initial']!=bridge.state(v)==rec['final']
        records[name] = rec
    return layers,records
