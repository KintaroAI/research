"""F526. Compute a passage preference without any query input."""
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from recsa_jointdata import TRAIN
from recsa_joint import STEPS
from subword_common import cosine,digest


class Prior(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.register_buffer('words',base.words.detach().clone())
        self.project = deepcopy(base.project)
        self.pos = nn.Parameter(base.pos[0].detach().clone())
        self.trunk = deepcopy(base.trunk)
        self.head = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self,ids):
        assert ids.ndim==2 and ids.size(1)==48
        x = F.layer_norm(self.words[ids],(256,))
        h = self.trunk(self.project(x)+self.pos)
        return self.head(torch.cat([h[:,:24].mean(1),h[:,24:].mean(1)],1))[:,0].float()


@torch.no_grad()
def encode(model,keys):
    ids = torch.as_tensor(keys,device='cuda',dtype=torch.long)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        parts = [model(x) for x in ids.reshape(-1,48).split(256)]
    out = torch.cat(parts).reshape(ids.shape[:-1])
    assert torch.isfinite(out).all()
    return out


def validate(keys,z,target,model=None):
    y = z[TRAIN:]
    if model is not None:
        y = y+encode(model,keys[TRAIN:])
    return [float(F.cross_entropy(y,target[TRAIN:])),float((y.argmax(1)==target[TRAIN:]).float().mean())]


def update(model,opt,keys,z,target,lr,pilot):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        u = model(keys.flatten(0,1)).view(-1,8)
    loss = F.cross_entropy(z+u,target)
    if pilot:
        assert (u==0).all()
        ref = (torch.logsumexp(z,1)-z.gather(1,target[:,None]).flatten()).mean()
        torch.testing.assert_close(loss,ref)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.param_groups[0]['lr'] = float(lr)
    opt.step()
    return torch.stack([loss.detach(),norm])


def fit(mode,out,base,lists,source):
    pilot,verify = mode=='preflight',mode=='verify'
    torch.manual_seed(5221)
    model = Prior(base).cuda()
    initial = base.project.weight.detach().clone()
    assert torch.equal(initial,model.project.weight) and model.project.weight.requires_grad
    assert not model.words.requires_grad
    keys,order,slots = [torch.as_tensor(lists[key],device='cuda',dtype=torch.long)
                        for key in ['key','order','slot']]
    z = torch.as_tensor(lists['cos'],device='cuda')/.07
    opt = torch.optim.AdamW(model.parameters(),lr=.0001,fused=True,weight_decay=.01)
    rates = cosine(STEPS[-1],128,.0001)
    levels,logs,weights = [validate(keys,z,slots)],[],[]
    np.testing.assert_array_equal(levels[0],source['training']['validation'][0])
    log = out/'training.npz'
    start = perf_counter()
    for i,lr in enumerate(rates,1):
        if not verify:
            r = order[i-1]
            logs.append(update(model,opt,keys[r],z[r],slots[r],lr,pilot))
            if pilot:
                assert torch.isfinite(logs[0]).all() and (logs[0]>0).all()
                assert torch.equal(initial,base.project.weight) and torch.equal(base.words,model.words)
                check = keys[r].flatten(0,1)
                score = encode(model,check)
                assert score.std()>0 and torch.equal(score,encode(model,check.flip(0)).flip(0))
                return dict(validation=levels[0],update=logs[0].cpu().tolist())
            if i%512==0:
                block = torch.stack(logs[-512:]).cpu().numpy()
                assert np.isfinite(block).all()
                print(i,'loss/norm',block.mean(0),'elapsed',round(perf_counter()-start,1),flush=True)
        if i in STEPS:
            path = out/f'prior-{i}.pt'
            if verify:
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            levels.append(validate(keys,z,slots,model))
            print(i,'validation',levels[-1],flush=True)
            assert np.isfinite(levels[-1]).all() and (i!=512 or levels[-1][1]>=.1)
            assert torch.equal(initial,base.project.weight) and torch.equal(base.words,model.words)
            assert not torch.equal(initial,model.project.weight)
            if not verify:
                torch.save(model.state_dict(),path)
            weights.append(digest(path))
    best = STEPS[int(np.argmin(np.array(levels)[1:,0]))]
    if not verify:
        np.savez(log,rates=rates,history=torch.stack(logs).cpu().numpy(),
                 levels=levels,seconds=perf_counter()-start)
    with np.load(log) as prior:
        np.testing.assert_array_equal(prior['levels'],levels)
        np.testing.assert_array_equal(prior['rates'],rates)
        seconds = float(prior['seconds'])
    model.load_state_dict(torch.load(out/f'prior-{best}.pt',map_location='cpu',weights_only=True))
    return model.eval(),dict(validation=levels,weights=weights,checkpoint=best,log=digest(log),
            seconds=seconds,parameters=sum(p.numel() for p in model.parameters()))
