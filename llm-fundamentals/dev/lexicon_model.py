"""F326. Literal matches of a set of shared symbols, with a smooth backward pass."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB, WIDTH, SYMBOLS, K = 10_000, 128, 512, 16
SEED = 3261
STEPS = 8192
CHECKS = (0,256,1024,2048,4096,STEPS)
ARMS = ('Initial','Adjacent','Rotated')


def rates():
    return .0003 + .00135 * (1 + np.cos(np.linspace(0.,np.pi,STEPS)))


def sequence():
    rng = np.random.default_rng(2831)
    return np.concatenate([rng.permutation(1024) for _ in range(8)])


def setup():
    assert torch.get_num_threads() == 3
    torch.use_deterministic_algorithms(True)


class Code(nn.Module):
    """One encoder for queries and candidates of either length."""
    def __init__(self,weights):
        super().__init__()
        g = torch.Generator().manual_seed(SEED)
        self.table = nn.Parameter(.1 * torch.randn(len(weights),WIDTH,generator=g))
        self.linear = nn.Parameter(torch.randn(SYMBOLS,WIDTH,generator=g)/math.sqrt(WIDTH))
        self.register_buffer('idf',torch.as_tensor(weights,dtype=torch.float32))

    def forward(self,ids,keep=None):
        w = self.idf[ids]
        if keep is not None:
            w = w * keep
        mean = F.embedding_bag(ids,self.table,mode='sum',per_sample_weights=w) / w.sum(1,keepdim=True)
        raw = F.linear(mean,self.linear)
        raw = raw - raw.mean(1,keepdim=True)
        return F.normalize(raw,dim=1) * math.sqrt(SYMBOLS)

    @torch.no_grad()
    def emit(self,ids,keep=None):
        x = torch.as_tensor(ids.reshape(-1,ids.shape[-1]),dtype=torch.long)
        if keep is not None:
            keep = torch.as_tensor(keep.reshape(x.shape))
        rows = self(x,keep).numpy()
        assert np.isfinite(rows).all()
        return rows.reshape(*ids.shape[:-1],SYMBOLS)


def activate(z):
    """Exactly K ones in the forward pass. Freeze the local threshold in backprop."""
    order = torch.argsort(z,dim=-1,descending=True,stable=True)
    threshold = z.detach().gather(1,order[:,K-1:K+1]).mean(1,keepdim=True)
    soft = torch.sigmoid((z-threshold)/.4)
    hard = torch.zeros_like(z).scatter_(1,order[:,:K],1)
    return hard + (soft-soft.detach())


def joint(model,tokens,rotate):
    left = activate(model(tokens[:,:64]))
    right = activate(model(tokens[:,64:]))
    if rotate:
        right = right.roll(1,0)
    scores = left @ right.T
    labels = torch.arange(len(tokens))
    ce = (F.cross_entropy(scores,labels) + F.cross_entropy(scores.T,labels))/2
    rate = torch.cat((left,right)).mean(0)
    penalty = (rate/(K/SYMBOLS)-1).square().mean()
    return ce + .1*penalty,(scores.detach(),ce.detach(),penalty.detach())


def rank(scores):
    """Per orientation. Exact ties are common for integer intersections."""
    best = scores == scores.amax(-1,keepdim=True)
    return (best.diagonal(dim1=-2,dim2=-1)/best.sum(-1)).float().mean()


def update(model,optim,tokens,rotate,lr):
    optim.param_groups[0]['lr'] = float(lr)
    optim.zero_grad(set_to_none=True)
    loss,(scores,ce,penalty) = joint(model,tokens,rotate)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    stats = torch.stack((loss.detach(),ce,penalty,rank(scores),rank(scores.T),norm))
    assert torch.isfinite(stats).all()
    optim.step()
    return stats.numpy()


@torch.no_grad()
def validate(model,val):
    left = activate(model(val[:,:64]))
    right = activate(model(val[:,64:]))
    panels = [x.reshape(-1,256,SYMBOLS) for x in (left,right)]
    overlap = panels[0] @ panels[1].transpose(-1,-2)
    assert (overlap == overlap.round()).all()
    diag = overlap.diagonal(dim1=1,dim2=2)
    usage = (left+right).sum(0)
    all_votes = torch.stack((rank(overlap),rank(overlap.transpose(-1,-2))))
    return dict(directions=all_votes.tolist(),score=float(all_votes.mean()),
                active=int((usage>0).sum()),peak=float(usage.max()/(2*len(left))),
                matched=float(diag.mean()),other=float((overlap.sum()-diag.sum())/
                                                      (diag.numel()*255))),overlap.numpy().astype('u1')


def fit(weights,rows,val,rotate):
    model = Code(weights)
    optim = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,foreach=False)
    batches = torch.as_tensor(rows,dtype=torch.long)
    order,eta = sequence(),rates()
    log = np.empty((STEPS,6),dtype='f4')
    history,validation = {},[]
    start = time.monotonic()
    for step in range(STEPS+1):
        if step:
            log[step-1] = update(model,optim,batches[order[step-1]],rotate,eta[step-1])
        if step in CHECKS:
            row,sim = validate(model,val)
            history[str(step)] = row
            validation.append(sim)
            print('Rotated' if rotate else 'Adjacent',step,row,round(time.monotonic()-start,2),flush=True)
        if time.monotonic()-start > 2700:
            raise TimeoutError('time budget for fit exceeded')
    assert all(int(s['step']) == STEPS for s in optim.state.values())
    payload = dict(stats=log,order=order,rates=eta,validation=np.stack(validation))
    return model,history,payload,time.monotonic()-start


def state(model):
    return {k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}
