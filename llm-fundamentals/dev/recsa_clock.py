"""F505. An exact recent band plus a binary partition of completed history."""
from functools import lru_cache
import math
import numpy as np
import torch

from recsa_core import qkv,update,rotate
from walk_checks import rotations

ARMS = ('Local','Raw','Bound','Cap','Both')
B,S,LIMIT = 128,16,3840


def layout(n):
    """Return one contiguous range for each pooled item. All groups precede the local band."""
    blocks = n//B
    assert n%B==0 and blocks>=4 and blocks.bit_count()==1
    levels = blocks.bit_length()-1
    records = np.zeros((blocks,levels*S,3),dtype=np.int64)
    offsets = np.cumsum([0]+[n//(8<<i) for i in range(levels-1)])
    for j in range(2,blocks):
        at = ptr = 0
        for level in reversed(range(levels)):
            if (j-1)>>level&1:
                size = 8<<level
                for _ in range(S):
                    records[j,ptr] = at,size,offsets[level]+at//size
                    ptr += 1
                    at += size
        assert at==(j-1)*B
    return records


@lru_cache(maxsize=8)
def plan(n,device):
    start,size,index = torch.tensor(layout(n),device=device).unbind(-1)
    blocks = torch.arange(n//B,device=device)[:,None]
    age = blocks*B-start-(size.float()-1)/2
    shift = (age-LIMIT).clamp_min(0)
    phi = shift[...,None]*10000.**(-torch.arange(32,device=device)/32)
    clock = torch.stack([phi.cos(),phi.sin()])
    mass = size.float().log()
    capped = mass-(size.sum(-1,keepdim=True)/LIMIT).clamp_min(1).log()
    mask = torch.zeros(n//B,B,2*B,device=device)
    mask.masked_fill_(torch.arange(2*B,device=device)>B+torch.arange(B,device=device)[:,None],-torch.inf)
    mask[0,:,:B] = -torch.inf
    return index,clock,mass,capped,mask


def roll(x,index):
    b,h,n,d = x.shape
    groups = x.reshape(b,h,n//8,8,d).mean(-2)
    bank = [groups]
    while bank[-1].size(2)>2*S:
        bank.append(bank[-1].unflatten(2,(-1,2)).mean(-2))
    entries = torch.cat(bank,2).index_select(2,index.flatten())
    return entries.view(b,h,*index.shape,d)


def nearby(x):
    blocks = x.unflatten(2,(-1,B))
    prev = torch.cat((torch.zeros_like(blocks[:,:,:1]),blocks[:,:,:-1]),2)
    return torch.cat((prev,blocks),3)


def mixture(q,k,v,arm):
    """Inputs already rotated. Single softmax shared by local and summary positions."""
    assert arm in ARMS
    b,h,n,d = q.shape
    index,clock,mass,capped,mask = plan(n,q.device)
    key,value = nearby(k),nearby(v)
    if arm!='Local':
        mean = roll(k,index)
        if arm in ('Bound','Both'):
            mean = rotate(mean,*clock)
        key = torch.cat((key,mean),-2)
        value = torch.cat((value,roll(v,index)),-2)
    query = q.unflatten(2,(-1,B))
    score = (query@key.transpose(-2,-1))*d**-.5
    score[...,:2*B] += mask
    if arm!='Local':
        prior = capped if arm in ('Cap','Both') else mass
        score[...,2*B:] += prior.unsqueeze(-2)
    y = score.softmax(-1)@value
    return y.reshape(b,h,n,d)


@torch.no_grad()
def forward(model,x,arm,position=None):
    # Only learned projections use BF16. Pooling, attention and phases use FP32.
    assert not torch.backends.cuda.matmul.allow_tf32
    rot = rotations(x.size(-1),x.device)
    state = model.table(x)
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = qkv(layer,state)
        y = mixture(rotate(q,*rot),rotate(k,*rot),v.float(),arm)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state = update(layer,state,y.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h = model.norm(state)
        select = h[:,-512:] if position is None else h[torch.arange(len(x),device=x.device),position]
        return model.read(select)
