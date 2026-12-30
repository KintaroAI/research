"""F440. Independent training phases with early message tests and frozen replay."""
import gc
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import courier_model as net
import listener_adapter as bridge
from subword_common import Step, cosine, digest, fingerprint, load, write
from subword_countwords import store


def rates(steps):
    return torch.as_tensor(cosine(steps,512,.0005),device='cuda')


def updates(kind,model,lm,x,wire=None):
    if wire is None:
        return (Step(model,x[:net.BATCH],net.source_objective(kind,lm)),)
    return net.listener_updates(model,lm,wire,x)


def update(ops,idx,ids,rate,writer):
    if writer:
        return ops[0](ids,rate)
    return torch.cat([f(idx,rate) for f in ops])


@torch.no_grad()
def pilot_wire(kind,heads,lm,sample):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        return net.source_wire(kind,heads,lm,sample)


@torch.no_grad()
def inspect(kind,heads,lm,sample,wire):
    if wire is None:
        wire = pilot_wire(kind,heads,lm,sample)
    return net.pilot(heads,lm,wire,sample)


def fit(out,mode,kind,lm,x,pilot,scale=None,wire=None,test_wire=None):
    local = wire is None
    assert local==(scale is not None)==(test_wire is None)
    key = ('A' if local else 'B')+kind
    path = out/(key+'.pt')
    report = out/(key+'.json')
    log = out/(key+'.npz')
    steps = len(x)//net.BATCH
    assert steps==(32768 if local else 16384)
    heads = net.fresh(kind,lm,scale)
    lr = rates(steps)
    base = dict(initial=bridge.state(heads),steps=steps,setup=digest(out/'setup.json'),
                rms_or_scale=scale,parameters=sum(p.numel() for p in heads.parameters()),
                writer=sum(p.numel() for p in heads.writer.parameters()) if local else 0)
    if mode=='verify':
        rec = load(report)
        for label,val in base.items():
            assert val==rec[label]
        heads.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        assert digest(path)==rec['weights'] and digest(log)==rec['log']
        assert inspect(kind,heads,lm,pilot,test_wire)==rec['pilots'][str(steps)]
        with np.load(log) as z:
            np.testing.assert_array_equal(z['rates'],lr.cpu().numpy())
            assert np.isfinite(z['trace']).all() and z['trace'].shape==(steps,4)
    else:
        assert not path.exists() and not report.exists()
        ops = updates(kind,heads,lm,x,wire)
        assert base['initial']==bridge.state(heads)
        iterations = torch.arange(len(x),device='cuda').reshape(steps,net.BATCH)
        trace = torch.empty(steps,4,device='cuda')
        pilots = {}
        torch.cuda.synchronize()
        start = time.monotonic()
        for j,(idx,rows) in enumerate(zip(iterations.unbind(),x.split(net.BATCH),strict=True),1):
            trace[j-1].copy_(update(ops,idx,rows,lr[j-1],local))
            if j%512==0:
                assert torch.isfinite(trace[j-512:j]).all()
            if j in (4096,steps):
                trial = inspect(kind,heads,lm,pilot,test_wire)
                pilots[str(j)] = trial
                print(key,'pilot',j,trial)
                if not net.qualified(trial):
                    write(out/'stopped.json',dict(stage=key,step=j,measures=trial))
                    raise RuntimeError('Uninformative pilot message')
            if j%4096==0:
                print(key,j,'elapsed',round(time.monotonic()-start,1),'losses',
                      trace[j-4096:j].mean(0).cpu().tolist())
        torch.cuda.synchronize()
        seconds = time.monotonic()-start
        del ops,iterations
        gc.collect()
        heads.zero_grad(set_to_none=True)
        trace_hash = store(out,key,dict(trace=trace.cpu().numpy(),rates=lr.cpu().numpy()),False)[0]
        torch.save(heads.state_dict(),path)
        rec = dict(**base,log=trace_hash,weights=digest(path),final=bridge.state(heads),
                   pilots=pilots,seconds=seconds)
        write(report,rec)
    assert rec['final']==bridge.state(heads)!=base['initial']
    assert all(net.qualified(q) for q in rec['pilots'].values())
    return heads.eval().requires_grad_(False),rec


@torch.no_grad()
def author_diagnostics(kind,heads,lm,x):
    wire = pilot_wire(kind,heads,lm,x)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        prefix = torch.cat([heads.predict(v) for v in wire.split(net.BATCH)])
        rec = {}
        if heads.restore is not None:
            pred = [heads.restore(lm,v[:,0]).argmax(2) for v in wire.split(128)]
            rec['restore'] = torch.cat(pred).cpu().numpy().astype('<u2')
    scores = bridge.score(lm,prefix,x[:,16:])
    rec.update({'direct_'+k:v for k,v in scores.items()})
    return rec


def data(corpus,starts):
    ids = np.lib.stride_tricks.sliding_window_view(corpus,24)[starts]
    return torch.as_tensor(ids,device='cuda').long()


def prepared(kind,models,sender,x,pilot):
    factor = net.calibration(kind,models,sender,x[:4096])
    pilot_wire = net.pack(kind,models,sender,pilot[:,:16],factor)
    train_wire = net.pack(kind,models,sender,x[:,:16],factor)
    # Bind the entire transmitted training array without retaining another GPU copy.
    assert train_wire.shape==(len(x),2,256) and train_wire.dtype==torch.float16
    hash_value = fingerprint(train_wire.cpu().numpy())
    return factor,pilot_wire,train_wire,hash_value
