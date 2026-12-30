"""F277. Adjacent F273 spans in a shared contrastive space, with the same rotated control."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import contrast_probe as task
from contrast_probe import FITS, REFERENCES, SPEC
import future_probe as probe
from future_probe import BATCH, CHECKS, HERE, sha, values
import subword_consequence as fit
import subword_events_run as reader
import subword_future as old
from subword_codec import payload, restore
from subword_common import digest, load, observations, vector, write

TEMPERATURE = .10


def contrast(x,y):
    """Off-diagonal rows are negatives. Both inputs participate in both directions."""
    def normalize(z):
        return F.normalize(z.float().flatten(1),dim=1)
    s = (normalize(x)@normalize(y).T)/TEMPERATURE
    t = torch.arange(len(x),device=x.device)
    return (F.cross_entropy(s,t)+F.cross_entropy(s.T,t))/2


def step(model,optimizer,x,y):
    optimizer.zero_grad(set_to_none=True)
    loss = contrast(model(x),model(y))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return torch.stack((loss.detach(),norm))


def analytic(device):
    eye = torch.eye(BATCH,device=device)[:,None,:].repeat(1,2,1)
    expected = math.log1p((BATCH-1)*math.exp(-1/TEMPERATURE))
    for y,goal in [(eye,expected),(eye.roll(1,0),expected+1/TEMPERATURE),
                   (torch.ones_like(eye),math.log(BATCH))]:
        assert abs(contrast(eye,y).item()-goal)<1e-5
    x,y = [eye.clone().requires_grad_() for _ in range(2)]
    for g in torch.autograd.grad(contrast(x,y),(x,y)):
        assert torch.isfinite(g).all() and g.norm(dim=-1).min()>0


def dependencies(f257,f259,f260,f267,f269,f273,cache):
    cfg,order,ids,bank,panels,decoded,archive = old.sources(f257,f259,f260,f267,f269,cache)
    assert digest(f273/'verified.json')==task.PRIOR
    prev,meta = load(f273/'verified.json'),load(f273/'setup.json')
    assert prev==load(f273/'scores.json') and prev['setup']==digest(f273/'setup.json')
    assert all(meta[k]==v for k,v in cfg.items()) and '3090' in cfg['device']
    assert old.save(f273/'starts.npz',order,True)==meta['starts']
    assert digest(f273/'updates.npz')==prev['training']['raw']
    assert digest(f273/'held.npz')==prev['held'] and digest(f273/'Future.npz')==prev['raw']['Future']
    with np.load(f273/'held.npz') as data:
        held = dict(data)
    with np.load(f273/'Future.npz') as data:
        mse = dict(data)
    bank['report'] = held['source']
    refs = dict(Raw=bank,MSE=mse)
    assert set(mse)==set(bank)
    frozen = reader.frozen(f259,'Vector').requires_grad_(False)
    assert fit.frozen_hash(frozen)==meta['frozen_state']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(spec_sha256=digest(SPEC),f273=task.PRIOR,starts=meta['starts'],
               frozen_state=meta['frozen_state'],temperature=TEMPERATURE)
    for m in ('contrast_probe','subword_contrast','audit277','test_subword_contrast'):
        cfg['code'][m] = digest(HERE/(m+'.py'))
    return cfg,frozen,ids,held,refs,panels,decoded,archive,prev


def search(name,key,panels,decoded):
    # Only completed current messages enter this branch. No successor or label enters the map.
    assert set(key)=={'report','natural','synthetic','roles','text'}
    result = probe.search(key,panels,decoded)
    if name!='Raw':
        z = values(key['natural'])-values(key['text']).mean(0,dtype='f8')
        result['examples'] = old.natural.examples(panels['natural'],dict(decoded=decoded['natural']),
                                                   old.gallery.cosine(z))
    return result


def references(refs,held,panels,decoded,prev,ids):
    arms = {}
    for name,source in [('Raw','Raw'),('MSE','Future')]:
        arms[name] = search(name,refs[name],panels,decoded)
        assert arms[name]==prev['arms'][source]
        score,_ = task.time_score(name,refs[name]['report'],held['target'],ids)
        assert score==prev['temporal']['arms'][source]
    return arms


def check_inputs(frozen,f257,ids,held,bank,panels,decoded,archive):
    old.check_archive(frozen,f257,bank,panels,decoded,archive)
    for split,left,right in [('report','source','target'),('validation','validation','validation_target')]:
        for name,side in zip((left,right),np.split(ids[split],2,axis=1),strict=True):
            np.testing.assert_array_equal(held[name],reader.send(frozen,np.ascontiguousarray(side,dtype='i8')))


def preflight(out,cfg,frozen,f273,train):
    analytic('cuda')
    assert task.controls()==probe.qualify()
    x,y = old.encode(frozen,train[:BATCH])
    for part,ids in zip((x,y),np.split(train[:BATCH],2,axis=1),strict=True):
        assert torch.equal(part,restore(reader.send(frozen,ids.astype('i8')),'cuda'))
    shifted = old.targets(y)
    assert torch.equal(shifted,y[torch.arange(-1,BATCH-1,device='cuda')]) and (y!=shifted).any()
    with np.load(f273/'updates.npz') as log:
        first = old.encode(frozen,train[:old.CHUNK])
        assert all(sha(z.half().cpu().numpy())==v.decode() for z,v in zip(first,log['hashes'][0],strict=True))
    source = payload(x.cpu().numpy())
    for target in (y,shifted):
        model = old.fresh()
        before = vector(model)
        opt = torch.optim.AdamW(model.parameters(),lr=0.)
        assert sha(before.cpu().numpy())==cfg['initial'] and not opt.state
        for rate in (0.,.001):
            opt.param_groups[0]['lr'] = rate
            pair = step(model,opt,x,target)
            assert torch.isfinite(pair).all() and (pair>0).all()
            assert torch.equal(before,vector(model))==(rate==0.)
        assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        keys = fit.key_wire(model,source)
        saved = target.clone()
        target.zero_()
        np.testing.assert_array_equal(keys,fit.key_wire(model,source))
        target.copy_(saved)
    assert fit.frozen_hash(frozen)==cfg['frozen_state']
    counts = dict(train=len(train),held=9216,bound=3,references=2,oracle=3,shift=BATCH,
                  source=2,contrast=3,gradients=2,wire=2,updates=4)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
    write(out/'setup.json',cfg)
    print(cfg['observations'])


def train(out,f273,frozen,ids,held,initial,replay=None):
    t0 = time.monotonic()
    models = {k:old.fresh() for k in FITS}
    assert all(sha(vector(m).cpu().numpy())==initial for m in models.values())
    path = out/'updates.npz'
    chunks = len(ids)//old.CHUNK
    trace = dict(sums=np.empty((chunks,2,256)),unchanged=np.empty(chunks,dtype='i8'),
                 hashes=np.empty((chunks,2),dtype='S64'))
    stream = old.stream(frozen,ids,**trace)
    with np.load(f273/'updates.npz') as log:
        prior = {k:log[k] for k in trace}
        first = log['Future_0']

    def validate(i):
        for k,m in models.items():
            x = trace[f'{k}_source_{i}'] = fit.key_wire(m,held['validation'])
            y = trace[f'{k}_target_{i}'] = fit.key_wire(m,held['validation_target'])
            if i==0:
                np.testing.assert_array_equal(x,first)
            history[k][str(i)] = task.history(x,y)
        print(i,[history[k][str(i)]['accuracy'] for k in FITS],flush=True)

    history = {k:{} for k in FITS}
    if replay is None:
        assert not path.exists() and not list(out.glob('*.pt'))
        opts = {k:torch.optim.AdamW(m.parameters(),lr=.001) for k,m in models.items()}
        assert all(not opt.state for opt in opts.values())
        log = torch.empty((CHECKS[-1],2,2),device='cuda')
        validate(0)
    for j,(x,y,rotated) in enumerate(stream):
        for k,v in prior.items():
            np.testing.assert_array_equal(trace[k][j],v[j])
        if replay is not None:
            continue
        for n,i in enumerate(range(0,old.CHUNK,BATCH)):
            b = slice(i,i+BATCH)
            index = j*(old.CHUNK//BATCH)+n
            for h,k in enumerate(FITS):
                log[index,h] = step(models[k],opts[k],x[b],(y,rotated)[h][b])
        if index+1 in CHECKS:
            assert torch.isfinite(log[:index+1]).all()
            validate(index+1)
    if replay is not None:
        assert replay['raw']==digest(path)
        for k,m in models.items():
            weights = out/(k+'.pt')
            assert replay['weights'][k]==digest(weights)
            m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        validate(CHECKS[-1])
        with np.load(path) as saved:
            for k,v in trace.items():
                np.testing.assert_array_equal(v,saved[k])
        assert all(history[k]['16384']==replay['history'][k]['16384'] for k in FITS)
        return models,replay
    assert index+1==CHECKS[-1]
    torch.cuda.synchronize()
    elapsed = time.monotonic()-t0
    trace['log'] = log.cpu().numpy()
    weights = {}
    for k,m in models.items():
        target = out/(k+'.pt')
        torch.save(m.state_dict(),target)
        weights[k] = digest(target)
    return models,dict(weights=weights,history=history,parameters=vector(models['Contrast']).numel(),
                       steps=index+1,raw=old.save(path,trace),seconds=elapsed,
                       unchanged=int(trace['unchanged'].sum()))


def main(mode,out,f257,f259,f260,f267,f269,f273,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,frozen,ids,held,keys,panels,decoded,archive,prev = dependencies(
        f257,f259,f260,f267,f269,f273,cache)
    out.mkdir(parents=True,exist_ok=True)
    if mode!='run':
        check_inputs(frozen,f257,ids,held,keys['Raw'],panels,decoded,archive)
    arms = references(keys,held,panels,decoded,prev,ids['report'])
    if mode=='preflight':
        return preflight(out,cfg,frozen,f273,ids['train'])
    saved = load(out/'setup.json')
    assert saved.pop('observations') and cfg==saved
    verify = mode=='verify'
    recorded = load(out/'scores.json') if verify else None
    models,info = train(out,f273,frozen,ids['train'],held,cfg['initial'],
                        recorded['training'] if verify else None)
    raw = {}
    pairs = {k:(keys[k]['report'],held['target']) for k in REFERENCES}
    for name,m in models.items():
        key = keys[name] = {k:fit.key_wire(m,v) for k,v in keys['Raw'].items()}
        arms[name] = search(name,key,panels,decoded)
        target = fit.key_wire(m,held['target'])
        pairs[name] = key['report'],target
        raw[name] = old.save(out/(name+'.npz'),dict(key,target=target),verify)
    time_result = task.temporal(pairs,ids['report'])
    lexical = load(f269/'verified.json')['lexical']
    paired = task.paired(arms,keys,panels,archive['natural']['controls'],lexical)
    gates,decision = task.decision(time_result,arms['Contrast'],paired)
    assert fit.frozen_hash(frozen)==cfg['frozen_state']
    data = dict(arms=arms,temporal=time_result,paired=paired,checks=gates,decision=decision,
                training=info,raw=raw,setup=digest(out/'setup.json'))
    if verify:
        assert recorded==data
        write(out/'verified.json',data)
    else:
        write(out/'scores.json',data)
    print(gates,decision)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    main(sys.argv[1],*map(Path,sys.argv[2:]))
