"""F415. Distillation from frozen full attention. Dense targets are training only."""
import time
import numpy as np
import torch
from torch import nn

from recsa_core import Pooler, build, candidates, qkv, rotate
from subword_common import stream, vector


def fresh(device='cuda', seed=4151):
    torch.manual_seed(seed)
    return nn.ModuleList(Pooler() for _ in range(4)).to(device)


def schedule():
    i = np.arange(1,401)
    return np.minimum(i/20,1) * np.minimum(1, 1/60+(400-i)*59/3600)


def loss(model, pools, ids, times, c=8, k=4):
    # All keys come from the frozen, unmodified dense forward.
    x = model.table(ids)
    rot = model.rot[:, :ids.size(1)]
    terms, penalties = [], []
    for layer, pool in zip(model.layers, pools, strict=True):
        q, key, _ = qkv(layer, x)
        q = q.index_select(-2,times)
        rq = rotate(q, *rot.index_select(1, times))
        rk = rotate(key, *rot)
        dense = (rq @ rk.transpose(-2,-1))/8
        future = torch.arange(ids.size(1), device=ids.device) > times[:,None]
        mass = dense.masked_fill(future, -torch.inf).softmax(-1)
        keys, _, shift = build(key, None, pool, c, k)
        penalties.append(shift)
        levels = []
        for level, ix, score, valid, _ in candidates(keys, q, times, rot, c, k):
            if not level:
                break
            target = mass.unflatten(-1,(-1,c**level)).sum(-1).gather(-1,ix)
            target = target.masked_fill(~valid, 0.)
            total = target.sum(-1, keepdim=True)
            prob = target / total.clamp_min(1e-12)
            logp = score.masked_fill(~valid,-1e10).log_softmax(-1)
            kl = (prob * (prob.clamp_min(1e-30).log()-logp)).sum(-1)
            keep = (total.squeeze(-1)>=1e-4)
            levels.append((kl*keep).sum()/keep.sum().clamp_min(1))
        terms.append(torch.stack(levels).sum())
        if layer is not model.layers[-1]:
            x = layer(x, rot)
    return torch.stack(terms).mean(), torch.stack(penalties).mean()


def stage(pools, number):
    for p in pools:
        p.stage(number)
    trainable = [p for p in pools.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=.01 if number==1 else .003, betas=(.9,.95),
                            weight_decay=0., fused=True)
    return trainable, opt


def step(model, pools, batch, times, phase, params, opt, rate):
    opt.zero_grad(set_to_none=True)
    kl, shift = loss(model,pools,batch,times)
    objective = kl if phase==1 else .1*kl+10*shift
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(params,1.)
    opt.param_groups[0]['lr'] = float(rate)
    opt.step()
    return torch.stack((kl.detach(),shift.detach(),norm,objective.detach()))


def gradient_check(model, batch):
    before = vector(model)
    pools = fresh()
    for phase in (1,2):
        params, opt = stage(pools,phase)
        assert len(params)==12
        frozen = [p for p in pools.parameters() if not p.requires_grad]
        saved = [p.clone() for p in frozen]
        p0 = vector(pools)
        for _ in range(2):
            stats = step(model,pools,batch,torch.arange(80,1024,64,device=batch.device),
                         phase,params,opt,.003)
            assert torch.isfinite(stats).all() and stats[2]>0
        assert all(torch.equal(a,b) and b.grad is None for a,b in zip(saved,frozen))
        assert not torch.equal(p0,vector(pools))
        assert all(p.grad is not None and p.grad.norm()>0 for p in params)
        assert torch.equal(before,vector(model)) and all(p.grad is None for p in model.parameters())


def train(model,f257,out):
    started = time.perf_counter()
    before = vector(model)
    pools = fresh()
    rng = np.random.default_rng(4151)
    train = stream(f257,'train')
    rows = rng.permutation(len(train)//1024)[:1600].reshape(400,4)
    sample = torch.as_tensor(train[rows[...,None]*1024 + np.arange(1024)].astype('i8'),device='cuda')
    positions = rng.integers(64,1024,(2,400,32))
    query = torch.as_tensor(positions,device='cuda')
    history = []
    for phase,peak in [(1,.01),(2,.003)]:
        params,opt = stage(pools,phase)
        for i, mult in enumerate(schedule()):
            row = step(model,pools,sample[i],query[phase-1,i],phase,params,opt,mult*peak)
            history.append(row)
            if (i+1)%50==0 or i==0:
                progress = torch.stack(history[-min(50,i+1):]).mean(0).cpu().numpy()
                print('pool',phase,i+1,progress.round(6), round(time.perf_counter()-started,2))
                assert np.isfinite(progress).all()
        torch.save(pools.state_dict(),out/f'phase{phase}.pt')
        assert torch.equal(before,vector(model))
    np.savez(out/'training.npz',rows=rows,positions=positions,stats=torch.stack(history).cpu().numpy())
    return pools.requires_grad_(False)
