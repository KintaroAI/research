"""F506. Keep more blocks exact and test a fixed weight by age scale."""
from functools import lru_cache
import math
import torch

from recsa_clock import B,S,LIMIT,roll,rotations,rotate,qkv,update
import recsa_clock as base

ARMS = ('Local1','Both1','Age1','Local4','Both4','Age4')
NEW = ARMS[2:]


def layout(n,h):
    records = base.layout(n)
    if h==1:
        return records
    assert h==4
    out = records.copy()
    out[:h-1] = 0
    out[h-1:] = records[:1-h]
    return out


@lru_cache(maxsize=8)
def plan(n,device,h):
    starts,size,index = torch.tensor(layout(n,h),device=device).unbind(-1)
    blocks = torch.arange(n//B,device=device)[:,None]
    age = blocks*B-starts-(size.float()-1)/2
    shift = (age-LIMIT).clamp_min(0)
    phase = shift[...,None]*10000.**(-torch.arange(32,device=device)/32)
    clock = torch.stack((phase.cos(),phase.sin()))
    capped = size.float().log()-(size.sum(-1,keepdim=True)/LIMIT).clamp_min(1).log()
    flat = torch.full_like(capped,math.log(8)).masked_fill(size==0,-torch.inf)
    local = blocks+torch.arange(-h,1,device=device)
    mask = torch.zeros(n//B,B,(h+1)*B,device=device)
    mask.masked_fill_(torch.arange((h+1)*B,device=device)>h*B+torch.arange(B,device=device)[:,None],
                      -torch.inf)
    mask.masked_fill_((local<0).repeat_interleave(B,-1).unsqueeze(1),-torch.inf)
    return local.clamp_min(0).flatten(),index,clock,capped,flat,mask


def band(x,idx,width):
    b,h,n,d = x.size()
    return x.unflatten(2,(-1,B)).index_select(2,idx).view(b,h,n//B,width,d)


def mixture(q,k,v,arm):
    assert arm in ARMS
    depth = int(arm[-1])
    width = B*(depth+1)
    b,h,n,d = q.shape
    local,index,clock,capped,flat,mask = plan(n,q.device,depth)
    key,value = band(k,local,width),band(v,local,width)
    use = not arm.startswith('Local')
    if use:
        key = torch.cat([key,rotate(roll(k,index),*clock)],-2)
        value = torch.cat([value,roll(v,index)],-2)
    score = (q.unflatten(2,(-1,B))@key.transpose(-2,-1))*d**-.5
    score[...,:width] += mask
    if use:
        score[...,width:] += (flat if arm.startswith('Age') else capped).unsqueeze(-2)
    return (score.softmax(-1)@value).reshape(b,h,n,d)


@torch.no_grad()
def forward(model,x,arm,position=None):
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
