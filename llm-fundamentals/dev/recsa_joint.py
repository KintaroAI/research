"""F522. Jointly read an earlier masked passage and the masked recent context."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from recsa_jointdata import TRAIN
from subword_common import cosine,digest

STEPS = (512,2048,4096)


class Correction(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.register_buffer('words',base.words.detach().clone())
        self.project = deepcopy(base.project)
        self.pos = nn.Parameter(torch.cat([base.pos[0],base.pos[1,:32]]).detach().clone())
        self.trunk = deepcopy(base.trunk)
        self.head = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,k,q):
        batch,count,width = k.shape
        views = torch.cat([k,q[:,None,:].expand(-1,count,-1)],2).flatten(0,1)
        x = F.layer_norm(self.words[views],(256,))
        y = self.trunk(self.project(x)+self.pos)
        z = torch.cat([y[:,:width].mean(1),y[:,width:].mean(1)],1)
        return self.head(z).float().reshape(batch,count)


def tensors(data):
    return [torch.as_tensor(data[k],device='cuda',dtype=torch.long) for k in ('key','query')]


@torch.no_grad()
def correct(model,k,q):
    scores = []
    for i in range(0,len(k),32):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            scores.append(model(k[i:i+32],q[i:i+32]))
    out = torch.cat(scores)
    assert torch.isfinite(out).all()
    return out


@torch.no_grad()
def validate(data,model=None):
    k,q,base,target = [x[TRAIN:] for x in data]
    s = base if model is None else base+correct(model,k,q)
    return [float(F.cross_entropy(s,target)),float((s.argmax(1)==target).float().mean())]


def step(model,opt,data,rows,lr,check=False):
    opt.zero_grad(set_to_none=True)
    k,q,base,target = [x[rows] for x in data]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model(k,q)
    loss = F.cross_entropy(base+z,target)
    if check:
        assert (z==0).all()
        ref = (base.logsumexp(1)-base.gather(1,target[:,None]).flatten()).mean()
        torch.testing.assert_close(loss,ref)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack([loss.detach(),norm])


def fit(mode,out,base,lists):
    pilot,verify = mode=='preflight',mode=='verify'
    torch.manual_seed(5221)
    model = Correction(base).cuda()
    ref = base.project.weight.detach().clone()
    assert torch.equal(ref,model.project.weight) and model.project.weight.requires_grad
    assert torch.equal(base.words,model.words) and not model.words.requires_grad
    data = tensors(lists)+[torch.as_tensor(lists['cos'],device='cuda')/.07,
                           torch.as_tensor(lists['slot'],device='cuda',dtype=torch.long)]
    order = torch.as_tensor(lists['order'],device='cuda')
    rates = cosine(STEPS[-1],128,.0001)
    opt = torch.optim.AdamW(model.parameters(),lr=.0001,fused=True,weight_decay=.01)
    log = out/'training.npz'
    levels,history,weights = [validate(data)],[],[]
    assert levels[0][1]>.20
    start = perf_counter()
    for i,lr in enumerate(rates,1):
        if not verify:
            history.append(step(model,opt,data,order[i-1],lr,pilot))
            if pilot:
                assert torch.isfinite(history[0]).all() and (history[0]>0).all()
                assert torch.count_nonzero(model.head[-1].weight)>0
                assert torch.equal(base.words,model.words) and torch.equal(base.project.weight,ref)
                return dict(validation=levels[0],step=history[0].cpu().tolist())
            if i%256==0:
                block = torch.stack(history[-256:]).cpu().numpy()
                print(i,'loss/norm',block.mean(0),'seconds',round(perf_counter()-start,1),flush=True)
                assert np.isfinite(block).all()
        if i in STEPS:
            path = out/f'joint-{i}.pt'
            if verify:
                model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            levels.append(validate(data,model))
            print(i,'validation',levels[-1],flush=True)
            assert np.isfinite(levels[-1]).all() and (i!=512 or levels[-1][1]>=.1)
            assert torch.equal(base.words,model.words) and torch.equal(base.project.weight,ref)
            assert not torch.equal(ref,model.project.weight)
            if not verify:
                torch.save(model.state_dict(),path)
            weights.append(digest(path))
    best = STEPS[np.argmin(np.array(levels)[1:,0])]
    if not verify:
        np.savez(log,rates=rates,history=torch.stack(history).cpu().numpy(),
                 levels=levels,seconds=perf_counter()-start)
    with np.load(log) as saved:
        np.testing.assert_array_equal(levels,saved['levels'])
        np.testing.assert_array_equal(rates,saved['rates'])
        seconds = float(saved['seconds'])
    model.load_state_dict(torch.load(out/f'joint-{best}.pt',weights_only=True,map_location='cpu'))
    summary = dict(validation=levels,weights=weights,checkpoint=best,log=digest(log),seconds=seconds,
                   trainable=sum(p.numel() for p in model.parameters()))
    print('checkpoint',best,'by held-out NLL',flush=True)
    return model.eval(),summary


def score(model,x,swap):
    k,q = tensors(x)
    return dict(original=x['cos']/.07,joint=correct(model,k,q).cpu().numpy(),
                displaced=correct(model,k,q[swap]).cpu().numpy())
