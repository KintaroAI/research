"""F420. Continue the same language model under four attention rules."""
import gc
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import recsa_pool as first
from recsa_core import predict, sparse
from subword_common import HERE, digest, load, observations, stream, vector, write

ev = first.ev
SPEC = HERE.parent/'tasks/00408-recsa-adapt.json'
MODULES = first.MODULES + ['recsa_adapt','test_recsa_adapt','audit420']
ARMS = ('Dense','Learned','Mean','Latest')
CHECKS = (0,100,400,800)


def data(f257):
    raw = stream(f257,'train')
    indices = np.random.default_rng(4201).permutation((len(raw)-1)//1024)[:3200].reshape(800,4)
    train = torch.as_tensor(raw[indices[...,None]*1024 + np.arange(1025)].astype('i8'), device='cuda')
    val = stream(f257,'validation')
    dev = torch.as_tensor(val[:16*1024+1].astype('i8'),device='cuda').unfold(0,1025,1024)
    step = np.arange(1,801)
    lr = .00005*np.minimum(step/40,1)*np.minimum(1,1/120+(800-step)*119/14400)
    return indices, train, dev, lr


def options(arm,pools):
    return {'Dense':None,'Learned':dict(pools=pools),'Mean':{},'Latest':dict(latest=True)}[arm]


def objective(model, rows, kwargs):
    ids = rows[:,:-1]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model(ids) if kwargs is None else predict(model,ids,**kwargs)
        return F.cross_entropy(z.flatten(0,1),rows[:,1:].flatten())


@torch.no_grad()
def validation(model,dev,kwargs):
    return float(torch.stack([objective(model,xy,kwargs) for xy in dev.split(4)]).mean()/math.log(2))


def optimizer(model):
    return torch.optim.AdamW(model.requires_grad_(True).parameters(),lr=0.,weight_decay=0.,
                             betas=(.9,.95),fused=True)


def update(model,opt,rows,lr,kwargs):
    opt.zero_grad(set_to_none=True)
    value = objective(model,rows,kwargs)
    value.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack((value.detach(),norm))


def verify_params(model,original,pools,fixed):
    assert torch.equal(fixed,vector(pools))
    assert all(p.grad is None and not p.requires_grad for p in pools.parameters())
    assert torch.equal(original['table.weight'][10000:],model.table.weight[10000:])
    assert all(not torch.equal(original[k],v) for k,v in model.named_parameters())


def qualify_step(model,pools,rows):
    original = {k:v.clone() for k,v in model.state_dict().items()}
    fixed = vector(pools)
    for name in ARMS:
        opt = optimizer(model)
        result = update(model,opt,rows,.00005,options(name,pools))
        assert torch.isfinite(result).all() and result[1]>0
        verify_params(model,original,pools,fixed)
        print('disposable',name,result.tolist(),torch.cuda.max_memory_allocated()/2**30)
        model.load_state_dict(original)
        model.zero_grad(set_to_none=True)
    model.requires_grad_(False)


def through_summary(device):
    # At the last query k=1 forces every non-current ancestor to remain
    # summarized. Pick a token represented only through a summary.
    torch.manual_seed(4201)
    for pool in (None,first.fit.Pooler(8).to(device).requires_grad_(False)):
        q,key,val = torch.randn(3,1,1,32,8,device=device)
        key.requires_grad_(True)
        val.requires_grad_(True)
        rot = torch.stack((torch.ones(32,4,device=device),torch.zeros(32,4,device=device)))
        output = sparse(q,key,val,rot,pool,c=2,k=1)
        output[0,0,-1,0].backward()
        for x in (key,val):
            assert torch.isfinite(x.grad).all() and (x.grad[0,0,:16].norm(dim=-1)>0).all()


def decision(results, difference):
    a,b = results['Dense'],results['Learned']
    kept,_ = ev.judge(a,b,difference)
    (names,_,_),(bits,lo,_) = difference
    adapted = 'negative'
    if names>=-.01 and bits>=.02:
        adapted = 'success' if lo>0 else 'inconclusive'
    return dict(substitute=kept,adaptation=adapted,decision=adapted if kept else 'negative')


def subset(panel):
    idx = np.array([0,1,128,129,256,257])
    variants = (2*idx[:,None]+np.arange(2)).flatten()
    return idx, ([panel[0][i] for i in idx],*(x[variants] for x in panel[1:-1]),panel[-1][:4])


def qualify(model,pools,rows,panel,archive,f258):
    from test_recsa_adapt import boundaries
    boundaries()
    through_summary('cuda')
    first.controls('cuda')
    first.check_dense(model,panel,f258)
    idx,part = subset(panel)
    for name in ARMS:
        x = ev.assess(model,part,options(name,pools))
        ref = np.load(archive/(name+'.npz'))
        np.testing.assert_allclose(x['scores'],ref['scores'][idx],atol=1e-6,rtol=0)
        np.testing.assert_allclose(x['cost'],ref['cost'][:4],atol=1e-6,rtol=0)
        if 'hits' in x:
            np.testing.assert_array_equal(x['hits'],ref['hits'][idx])
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        batch = rows[:,:-1]
        broken = batch.clone()
        broken[:,733:] = (broken[:,733:]+107)%10000
        sel = (slice(None),torch.tensor([16,486,732],device='cuda'))
        one,two = [predict(model,x,pools,select=sel) for x in (batch,broken)]
        assert torch.equal(one,two)
    qualify_step(model,pools,rows)
    return dict(archive=(0,4),schedule=(0,800),dense=(0,4),prefix=(0,166),replay=(0,4),
                update=(0,4),gradients=(0,2),decision=(0,6))


def savepoint(out, name, n):
    return out/f'{name}-{n}.pt'


def run_arm(out, name, model, pools, batch, dev, rate, indices):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt = optimizer(model)
    kwargs = options(name,pools)
    original = {k:v.clone() for k,v in model.state_dict().items()}
    fixed = vector(pools)
    values = [validation(model,dev,kwargs)]
    steps = []
    elapsed = 0.
    start = time.perf_counter()
    print(name,'start',values[0],flush=True)
    for i in range(len(rate)):
        stats = update(model,opt,batch[i],rate[i],kwargs)
        steps.append(stats)
        if (i+1)%50==0 or i==0:
            info = torch.stack(steps[-50:]).mean(0).cpu().numpy()
            assert np.isfinite(info).all()
            print(name,i+1,'train',info,'elapsed',round(elapsed+time.perf_counter()-start,2))
        if i+1 in CHECKS:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            verify_params(model,original,pools,fixed)
            values.append(validation(model,dev,kwargs))
            print(name,i+1,'validation',values[-1],flush=True)
            assert values[-1]<4.
            torch.save(model.state_dict(),savepoint(out,name,i+1))
            start = time.perf_counter()
    np.savez(out/f'{name}-train.npz',rows=indices,steps=torch.stack(steps).cpu().numpy(),
             rate=rate,bits=np.array(values),seconds=elapsed,peak=torch.cuda.max_memory_allocated())


def score(out,name,panel,model,pools,dev,verify):
    kwargs = options(name,pools)
    trainlog = out/f'{name}-train.npz'
    record = np.load(trainlog)
    model.requires_grad_(False)
    if verify:
        for j,i in enumerate(CHECKS):
            if i:
                model.load_state_dict(torch.load(savepoint(out,name,i),map_location='cpu',weights_only=True))
            score = validation(model,dev,kwargs)
            np.testing.assert_allclose(record['bits'][j],score,rtol=0,atol=1e-6)
    raw = ev.assess(model,panel,kwargs)
    path = out/f'{name}.npz'
    if verify:
        saved = dict(np.load(path))
        for field in raw:
            np.testing.assert_allclose(raw[field],saved[field],rtol=0,atol=1e-6)
        raw = saved
    else:
        np.savez(path,**raw)
    detail = ev.summary(raw)
    print(name,detail)
    return raw,dict(detail,raw=digest(path),log=digest(trainlog),validation=record['bits'].tolist(),
                    checkpoints=[digest(savepoint(out,name,i)) for i in CHECKS[1:]],
                    seconds=float(record['seconds']),peak=int(record['peak']))


def main(mode,out,f257,cache,f228,f242,f258,f415):
    out.mkdir(parents=True,exist_ok=True)
    setup,panel,model = first.inputs(SPEC,MODULES,f257,cache,f228,f242,f258)
    old = load(f415/'verified.json')
    assert old==load(f415/'scores.json') and old['setup']==digest(f415/'setup.json')
    prior = load(f415/'setup.json')
    assert all(setup['code'][k]==v for k,v in prior['code'].items())
    assert setup['device_id']==prior['device_id']
    setup['f415'] = digest(f415/'verified.json')
    for name in ARMS:
        assert old[name]['raw']==digest(f415/f'{name}.npz')
    assert old['stages'][1]==digest(f415/'phase2.pt')
    pools = first.fit.fresh().requires_grad_(False)
    pools.load_state_dict(torch.load(f415/'phase2.pt',weights_only=True))
    indices,batch,dev,rate = data(f257)
    assert len(np.unique(indices))==3200 and rate.shape==(800,)
    np.testing.assert_allclose(rate[[0,39,679,799]],.00005*np.array([1/40,1,1,1/120]))
    if mode=='preflight':
        groups = qualify(model,pools,batch[0],panel,f415,f258)
        setup['observations'] = observations(SPEC,groups)
        write(out/'setup.json',setup)
        print(setup['observations'])
        return
    verify = mode=='verify'
    assert verify or mode=='run'
    saved = load(out/'setup.json')
    setup['observations'] = saved['observations']
    assert saved==setup and all(m['value']==0 for m in saved['observations'])
    result = dict(setup=digest(out/'setup.json'))
    arrays = {}
    for name in ARMS:
        model = ev.load_reader(f258/'terminal.pt')
        if not verify:
            assert not savepoint(out,name,100).exists()
            run_arm(out,name,model,pools,batch,dev,rate,indices)
        arrays[name],result[name] = score(out,name,panel,model,pools,dev,verify)
    for name in ARMS:
        result['change'+name] = ev.compare(arrays[name],dict(np.load(f415/f'{name}.npz')))
        if name!='Learned':
            delta = ev.compare(arrays['Learned'],arrays[name])
            result['vs'+name] = delta
            result['above'+name] = ev.judge(result[name],result['Learned'],delta)[1]
    result.update(decision(result,result['changeLearned']))
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('replacement',result['substitute'],'improved',result['adaptation'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
