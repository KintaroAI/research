"""F485. Freeze all but the query and key maps for one head."""
import gc
import time

import numpy as np
import torch

from recsa_address import aux,train,vector,coach,plan

PARAMETER = 'layers.3.qkv.weight'


def rows(matrix):
    assert matrix.shape==(768,256)
    index = torch.arange(768,device=matrix.device)
    return (index%256<64)&(index<512)


def prepare(model):
    model.requires_grad_(False).zero_grad(set_to_none=True)
    matrix = model.layers[-1].qkv.weight
    assert dict(model.named_parameters())[PARAMETER] is matrix
    keep = rows(matrix)
    matrix.requires_grad_(True)
    matrix.register_hook(lambda grad: grad.masked_fill(~keep[:,None],0.))
    return torch.optim.AdamW([matrix],lr=0.,weight_decay=0.,betas=(.9,.95),fused=True)


def check(model,initial,opt):
    for key,value in model.named_parameters():
        if key!=PARAMETER:
            assert not value.requires_grad and value.grad is None and torch.equal(initial[key],value)
            continue
        free = rows(value)
        changed = (value!=initial[key]).sum(1)
        assert changed[free].min()>0 and changed[~free].max()==0
        state = opt.state[value]
        for data in (state['exp_avg'],state['exp_avg_sq'],value.grad):
            assert torch.isfinite(data).all() and torch.count_nonzero(data[~free])==0
        count = int(changed.sum())
    return count


def qualify(model,pools,row,goal,cue):
    """Match the unconstrained pre-clipping gradient on the two preserved blocks."""
    target = torch.tensor(goal,device=row.device)
    signal = torch.tensor(cue,device=row.device)
    start = {k:v.detach().clone() for k,v in model.state_dict().items()}
    frozen = vector(pools)
    width = model.layers[-1].qkv.weight
    chosen = rows(width)
    assert chosen.sum()==128 and int(chosen.sum())*256==32768
    x,y = train.inputs(row,4096)
    def grad():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,parts = aux.forward(model,pools,x,target-1,signal)
            nll = torch.nn.functional.cross_entropy(logits[0],y[0],reduction='none')
            loss = coach.combine(nll,target)[0]+aux.WEIGHT*parts.mean()
        loss.backward()
        return loss.detach(),width.grad.detach().clone()

    model.requires_grad_(True)
    unrestricted,expected = grad()
    # Capture this very backward pass just before the mask. Atomic sums in
    # two different passes can round to adjacent bfloat16 gradients.
    before = []
    handle = width.register_hook(lambda g: before.append(g.detach().clone()))
    opt = prepare(model)
    restricted,actual = grad()
    assert torch.equal(unrestricted,restricted) and torch.count_nonzero(actual[~chosen])==0
    handle.remove()
    assert len(before)==1 and torch.equal(before[0][chosen],actual[chosen])
    delta = (actual[chosen]-expected[chosen]).norm()/expected[chosen].norm()
    alignment = torch.nn.functional.cosine_similarity(actual[chosen].flatten(),expected[chosen].flatten(),dim=0)
    assert delta<.002 and alignment>.99999
    print('Gradient relative norm difference',float(delta),'cosine',float(alignment))
    assert torch.count_nonzero(expected[~chosen])>0
    step = aux.update(model,pools,opt,row,target,signal,.00004)
    assert torch.isfinite(step).all() and step[3]>0
    changed = check(model,start,opt)
    assert torch.equal(frozen,vector(pools))
    print('Protected step',int(signal),changed,'of 32768 moved.')


def practice(out,arm,model,pools,batch,schedule,dev):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    frozen = vector(pools)
    orig = {k:v.clone() for k,v in model.state_dict().items()}
    trace = [train.validate(model,pools,dev)]
    print(arm,0,'validation',trace[-1],flush=True)
    opt = prepare(model)
    counts = []
    labels = np.bitwise_xor(schedule['left']+128,64 if arm=='LearnedOffset' else 0)
    cue = torch.as_tensor(labels,device='cuda')
    targets = torch.as_tensor(schedule['target'],device='cuda')
    history = []
    elapsed = 0.
    start = time.perf_counter()
    for i,lr in enumerate(schedule['rate'],1):
        history.append(aux.update(model,pools,opt,batch[i-1],targets[i-1],cue[i-1],lr))
        if i%512==0 or i==1:
            values = torch.stack(history[-512:]).cpu().numpy()
            assert np.isfinite(values).all() and values[:,3].min()>0
            print(arm,i,'total, ordinary, target, gradient, three address losses',
                  values.mean(0).round(5).tolist(),'elapsed',round(elapsed+time.perf_counter()-start,2),flush=True)
        if i in plan.STEPS:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            counts.append(check(model,orig,opt))
            assert torch.equal(frozen,vector(pools))
            trace.append(train.validate(model,pools,dev))
            print(arm,i,'validation',trace[-1],flush=True)
            assert np.isfinite(trace).all() and max(trace[-1])<4
            torch.save(model.state_dict(),train.savepoint(out,arm,i))
            start = time.perf_counter()
    model.requires_grad_(False).zero_grad(set_to_none=True)
    np.savez(out/f'{arm}-train.npz',**schedule,cue=labels,moved=np.array(counts),steps=torch.stack(history).cpu().numpy(),
             validation=np.array(trace),seconds=elapsed,peak=torch.cuda.max_memory_allocated())
