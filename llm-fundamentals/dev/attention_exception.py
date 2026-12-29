"""F188. Split off one old KV, average the remainder, and keep the total vote."""
from functools import lru_cache
import math
import numpy as np
import torch
from torch.nn import functional as F

import search_tree as tree
from crossed import sinusoid
import search_last as last

ARMS=('Time8','Time16','Random','Key','Value')


@lru_cache(None)
def random_slots(t,size):
    """One fixed seeded address per aligned group for every head and passage."""
    return np.random.default_rng(188+size).integers(size,size=t//size)


def split(kv,size,arm):
    """kv [heads,T,2,D], return pairs of representatives and the exceptional offsets."""
    h,t,_,d=kv.shape
    x=kv.unflatten(1,(-1,size))
    mean=x.mean(2)
    if arm=='Random':
        j=torch.as_tensor(random_slots(t,size),device=x.device).expand(h,-1)
    else:
        c={'Key':0,'Value':1}[arm]
        distance=(x[:,:,:,c]-mean[:,:,None,c]).square().sum(-1)
        j=distance.argmax(2)
    ix=j+torch.arange(0,t,size,device=x.device)
    kept=kv[torch.arange(h,device=x.device)[:,None],ix]
    rest=(mean*size-kept)/(size-1)
    return torch.stack([kept,rest],dim=2).flatten(1,2),ix


def tile(z,arm,check=False):
    t,h,_,d=z.shape
    if t%128 or arm not in ARMS:
        raise ValueError('invalid tiling')
    q,k,v=z.transpose(0,1).unbind(2)
    queries=q.unflatten(1,(-1,32))
    anchors=torch.arange(0,t,32,device=z.device)
    base=tree.build(k,v)
    route=tree.descend(queries[:,:,0],base,tree.local_start(anchors))
    local=(anchors//128*128)[:,None]+torch.arange(-128,128,device=z.device)
    old=(route.winners[...,None]*32+torch.arange(32,device=z.device)).flatten(-2)
    initial=torch.cat((local.expand(h,-1,-1),old),dim=-1)
    raw=torch.stack([k,v],dim=2)
    tables,ids,counts=[raw],[initial],[k.new_zeros(384)]
    visible=[initial[:,-1]]
    spans=[]
    offset=t
    parts=16 if arm=='Time16' else 8
    for node,ix in route.rejected:
        size=node.size//parts
        group=(ix[...,None]*parts+torch.arange(parts,device=z.device)).flatten(-2)
        if arm.startswith('Time'):
            buf=raw.unflatten(1,(-1,size)).mean(2)
            weight=k.new_full((group.size(-1),),math.log(size))
            index=group
            if check:
                pick=torch.full_like(group[:,-1],-1)
        else:
            buf,picked=split(raw,size,arm)
            index=(group[...,None]*2+torch.arange(2,device=z.device)).flatten(-2)
            weight=k.new_tensor([0.,math.log(size-1)]).repeat(group.size(-1))
            pick=picked.gather(1,group[:,-1].clamp_min(0)).masked_fill(group[:,-1]<0,-1)
            visible.append(pick)
        tables.append(buf)
        counts.append(weight)
        ids.append((index+offset).masked_fill(index<0,-1))
        if check:
            spans.append((size,group[:,-1],pick))
        offset+=buf.size(1)
    ids=torch.cat(ids,dim=-1)
    key,value=tree.take(torch.cat(tables,dim=1),ids).unbind(-2)
    j=torch.arange(32,device=z.device)[:,None]+anchors[:,None,None]
    bias=torch.cat(counts).expand(h,t//32,32,-1).masked_fill(ids.unsqueeze(-2)<0,-torch.inf)
    bias[...,:256].masked_fill_(local[None,:,None,:]>j,-torch.inf)
    y=F.scaled_dot_product_attention(queries,key,value,attn_mask=bias)
    diag=None
    if check:
        diag=(initial[:,-1],spans,key[:,-1],value[:,-1],bias[:,-1,-1])
    return y.reshape(h,t,d).transpose(0,1).flatten(1),torch.cat(visible,dim=1),diag


def reader(model,x,arm,inspect=False):
    b,t=x.shape
    state=model.embed(x)+sinusoid(model.width,x.device)[:t]
    initial=state[:,-1]
    cache,opened,details=[],[],[]
    for layer in model.layers:
        z=last.head(layer.qkv(layer.norm1(state)).unflatten(-1,(4,3,64)))
        a,indices,diag=tile(z,arm,inspect)
        y=a.view(t,b,256).transpose(0,1)
        cache.append((z,y[:,-1]))
        opened.append(indices.reshape(b,4,-1))
        if inspect:
            details.append((z,a[-1],diag))
        state=last.residual(layer,state,y)
    result=last.logits(model,state if inspect else state[:,-1])
    full=last.last(model,x,cache,initial,'AllFinal')[0]
    return result,full,torch.stack(opened,dim=1),details
