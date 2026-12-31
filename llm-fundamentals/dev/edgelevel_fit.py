"""F487. Frozen Q4 leaves, a tied parent or direct access to the four children."""
from copy import deepcopy
import gc
import time
import numpy as np
import torch
from torch import nn

import bitmerge_fit as prior
import bitmerge_io as io
import envelope_fit as env
import listener_adapter as bridge
from edgelevel_panel import STEPS,BATCH
from subword_common import Step, cosine, digest, load, write
from subword_countwords import store

FITS = ('Short','Direct','DirectLatest','DirectBroken','Tree','TreeLatest','TreeBroken')


def quantize(x):
    y = x.half().float()
    midpoint = (torch.clamp((y.abs()*8).floor(),max=7)+.5)/8
    wire = torch.where(y>=0,midpoint,-midpoint)
    return (wire.detach()+(y-y.detach())).half()


class Receiver(nn.Module):
    literal = False
    receive = env.Reader.receive

    def __init__(self,source):
        super().__init__()
        self.readout = deepcopy(source.readout)
        self.scale = source.scale


class Merge(nn.Module):
    def __init__(self,label,source):
        super().__init__()
        assert label in (*FITS,'Frozen') and source.design=='Soft28'
        self.label = label
        self.kind = 'Broken' if label.endswith('Broken') else label
        self.direct = label.startswith('Direct')
        self.parent = deepcopy(source.parent)
        self.message = Receiver(source.message)
        if self.direct:
            self.extra = nn.Linear(56,512,bias=False)
            nn.init.zeros_(self.extra.weight)
        self.requires_grad_(label!='Frozen')

    def values(self,pair,older=None):
        assert pair.shape[1:]==(2,28)
        first,act,norm,last = self.parent
        h = first(pair.float().flatten(1))
        if older is not None:
            assert self.direct and pair.shape==older.shape
            h = h+self.extra(older.float().flatten(1))
        residual = env.sign(pair[:,1].float())
        return (last(norm(act(h))).float()+.25*residual).tanh()

    def terminal(self,pair):
        return env.sign(self.values(pair))

    def summary(self,pair):
        return quantize(self.values(pair))

    def emit(self,leaves,broken=False):
        assert leaves.shape[1:]==(4,28)
        newest = leaves[:,2:]
        if self.label=='Short':
            return self.terminal(newest)
        older = newest if self.label.endswith('Latest') else leaves[:,:2]
        if broken:
            assert self.kind=='Broken'
            older = older.roll(len(older)//2,0)
        if self.direct:
            return env.sign(self.values(newest,older))
        return self.terminal(torch.stack((self.summary(older),self.summary(newest)),1))


def fresh(label,source):
    torch.manual_seed(4873)
    return Merge(label,source).cuda().train(label!='Frozen')


@torch.no_grad()
def raw_edges(rows,models,writer,source):
    assert rows.shape[1]==192
    bank = prior.features(rows,models,writer)
    return [io.messages(source.leaf_codes,v) for v in bank.split(2,dim=1)]


@torch.no_grad()
def cache(rows,models,writer,source):
    assert rows.shape==(STEPS*BATCH,214)
    size = 64*BATCH
    result = torch.empty(len(rows),4,28,dtype=torch.half,device='cuda')
    for j,dst in enumerate(result.split(size)):
        section = rows[j*size:(j+1)*size,:192]
        pair = raw_edges(section,models,writer,source)
        dst.copy_(torch.cat([quantize(v) for v in pair],1))
        if (j+1)%16==0:
            print('Feature batches',j+1)
    assert torch.isfinite(result).all()
    return result


def check_update(label,source,lm,bank,targets):
    layer = fresh(label,source)
    initial = bridge.state(layer)
    if layer.direct:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            assert torch.equal(layer.emit(bank),layer.terminal(bank[:,2:]))
    sample = torch.arange(BATCH,device='cuda')
    step = Step(layer,sample,prior.objective(lm,bank,targets))
    assert bridge.state(layer)==initial
    trace = step(sample,torch.tensor(.0005,device='cuda'))
    assert torch.isfinite(trace).all() and trace[1]>0 and bridge.state(layer)!=initial
    y = bank[:BATCH].float().requires_grad_()
    calls = []
    handle = layer.parent[0].register_forward_pre_hook(lambda _,args:calls.append(args[0]))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        bits = layer.emit(y)
    handle.remove()
    assert torch.equal(bits.abs(),torch.ones_like(bits))
    grad,*paths = torch.autograd.grad(bits.sum(),[y,*calls])
    assert len(paths)==(3 if label.startswith('Tree') else 1)
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in paths)
    assert torch.isfinite(grad).all() and bool((grad[:,2:].abs().sum((0,2))>0).all())
    if label=='Short' or label.endswith('Latest'):
        assert grad[:,:2].abs().sum()==0
    else:
        assert bool((grad[:,:2].abs().sum((0,2))>0).all())
    if layer.kind=='Broken':
        alter = y.clone()
        alter[:,:2] = y[:,:2].roll(BATCH//2,0)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            assert torch.equal(layer.emit(y,True),layer.emit(alter))


def practice(out,model,lm,bank,y,pilot,targets,rates):
    idx = torch.arange(STEPS*BATCH,device='cuda').view(STEPS,BATCH)
    initial = bridge.state(model)
    step = Step(model,idx[0],prior.objective(lm,bank,y))
    assert bridge.state(model)==initial
    trace = torch.empty(STEPS,2,device='cuda')
    tests = {}
    torch.cuda.synchronize()
    begin = time.monotonic()
    for i,sample in enumerate(idx):
        trace[i].copy_(step(sample,rates[i]))
        n = i+1
        if n%512==0:
            assert torch.isfinite(trace[n-512:n]).all()
        if n in (1024,4096):
            stats = tests[str(n)] = prior.inspect(model,lm,pilot,targets)
            print(model.label,n,'pilot',stats)
            if stats['saving']<.02 or not np.isfinite(list(stats.values())).all():
                write(out/'stopped.json',dict(arm=model.label,pilots=tests))
                raise RuntimeError('Pilot stop')
    torch.cuda.synchronize()
    return tests,trace,time.monotonic()-begin


def fit(label,source,lm,bank,y,pilot,targets,out,verify):
    model = fresh(label,source)
    rates = torch.tensor(cosine(STEPS,128,.0005),device='cuda')
    info,path,log = (out/(label+v) for v in ('.json','.pt','.npz'))
    assert all(p.requires_grad for p in model.parameters())
    meta = dict(initial=bridge.state(model),setup=digest(out/'setup.json'),
                params=sum(p.numel() for p in model.parameters()))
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
        tests,trace,seconds = practice(out,model,lm,bank,y,pilot,targets,rates)
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,label,dict(trace=trace.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        data = dict(**meta,weights=digest(path),log=h,final=bridge.state(model),
                    pilots=tests,seconds=seconds)
        write(info,data)
    model.eval().requires_grad_(False)
    assert meta['initial']!=bridge.state(model)==data['final']
    assert prior.inspect(model,lm,pilot,targets)==data['pilots'][str(STEPS)]
    assert all(v['saving']>=.02 for v in data['pilots'].values())
    return model,data
