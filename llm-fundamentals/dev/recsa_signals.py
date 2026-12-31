"""F461. Train a reader to open a useful path. The label never enters normal attention."""
import gc
import time

import numpy as np
import torch
from torch.nn import functional as F

import recsa_grad as kernel
from recsa_resume import fit,plan,coach,train,vector

ARMS = ('LearnedAddress','LearnedOffset')
WEIGHT = .02


def path(query,keys,rot,stop,cue):
    """Loss on one label and one query. Complete nodes only at interior levels.

    The training branch observes its target. All other choices are detached.
    We retain invalid trailing indices with a mask to keep a fixed tensor size.
    """
    assert len(keys)==3 and keys[-1].shape[0]==64
    slot = torch.arange(64,device=query.device)
    ids = slot
    losses = []
    for level in (2,1,0):
        block = 8**level
        now = stop//block
        target = cue//block
        live = ids<=now
        distance = (live.sum()-1-slot).clamp_min(0)
        rotated = kernel.core.rotate(query,rot[0][distance],rot[1][distance])
        logits = (rotated*keys[level].index_select(0,ids)).sum(1)*.125
        candidate = ids==target
        competing = ids<now if level else live
        logits = logits.masked_fill(~competing,-1.e30)
        losses.append(logits.logsumexp(0)-torch.where(candidate,logits,0.).sum())
        if level:
            rank = logits.detach().masked_fill(candidate|(ids==now),1.e30)
            parents = ids.index_select(0,rank.topk(8).indices.sort().values)
            ids = parents.repeat_interleave(8)*8+slot%8
    return torch.stack(losses)


def forward(model,pools,ids,stop,cue):
    x = model.table(ids)
    for i,(layer,pool) in enumerate(zip(model.layers,pools,strict=True)):
        q,k,v = kernel.core.qkv(layer,x)
        keys,values,_ = kernel.core.build(k,v,pool,8,8)
        h,_ = kernel.apply(q,keys,values,model.rot)
        if i==len(model.layers)-1:
            with torch.autocast('cuda',enabled=False):
                query = q[0,0].index_select(0,stop.reshape(1))
                costs = path(query,[item[0,0] for item in keys],model.rot,stop,cue)
        x = kernel.core.update(layer,x,h)
    return model.read(model.norm(x)),costs


def update(model,pools,opt,row,target,cue,lr):
    opt.zero_grad(set_to_none=True)
    x,y = train.inputs(row,4096)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z,parts = forward(model,pools,x,target-1,cue)
        plain = F.cross_entropy(z[0],y[0],reduction='none')
        objective,word = coach.combine(plain,target)
        total = objective+WEIGHT*parts.mean()
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.cat([torch.stack([total.detach(),plain.detach().mean(),word.detach(),norm]),parts.detach()])


def practice(out,arm,model,pools,batch,schedule,dev):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = vector(pools)
    orig = {k:v.clone() for k,v in model.state_dict().items()}
    trace = [train.validate(model,pools,dev)]
    print(arm,0,'validation',trace[-1],flush=True)
    opt = fit.optimizer(model)
    labels = np.bitwise_xor(schedule['left']+128,64 if arm=='LearnedOffset' else 0)
    cue = torch.as_tensor(labels,device='cuda')
    targets = torch.as_tensor(schedule['target'],device='cuda')
    history = []
    elapsed = 0.
    start = time.perf_counter()
    for i,lr in enumerate(schedule['rate'],1):
        history.append(update(model,pools,opt,batch[i-1],targets[i-1],cue[i-1],lr))
        if i%512==0 or i==1:
            values = torch.stack(history[-512:]).cpu().numpy()
            assert np.isfinite(values).all() and values[:,3].min()>0
            print(arm,i,'total, ordinary, target, gradient, three address losses',
                  values.mean(0).round(5).tolist(),'elapsed',round(elapsed+time.perf_counter()-start,2),flush=True)
        if i in plan.STEPS:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            fit.verify_params(model,orig,pools,frozen)
            trace.append(train.validate(model,pools,dev))
            print(arm,i,'validation',trace[-1],flush=True)
            assert np.isfinite(trace).all() and max(trace[-1])<4
            torch.save(model.state_dict(),train.savepoint(out,arm,i))
            start = time.perf_counter()
    model.requires_grad_(False).zero_grad(set_to_none=True)
    np.savez(out/f'{arm}-train.npz',**schedule,cue=labels,steps=torch.stack(history).cpu().numpy(),
             validation=np.array(trace),seconds=elapsed,peak=torch.cuda.max_memory_allocated())
