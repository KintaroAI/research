"""F186. Change only the question's last row. All arms read the same sparse prefix."""
import math
import torch
import torch.nn.functional as F

from crossed import sinusoid
from attention_tiles import tiled
import search_tree as tree

ARMS=('Shared','Fresh','Recent','Marked','AllFinal')


def residual(layer,x,y):
    x=x+layer.out(y)
    return x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))


def head(z):
    b,t,h,c,d=z.shape
    return z.permute(1,0,2,3,4).reshape(t,b*h,c,d)


def logits(model,x):
    return F.linear(model.norm(x),model.embed.weight)


def prefix(model,x):
    """Prefill the F180 tiled reader once. Return cache, final embedding and hidden states."""
    b,t=x.shape
    state=model.embed(x)+sinusoid(model.width,x.device)[:t]
    initial=state[:,-1]
    cache=[]
    for block in model.layers:
        z=head(block.qkv(block.norm1(state)).unflatten(-1,(4,3,64)))
        y=tiled(z,parts=8).reshape(t,b,256).transpose(0,1)
        cache.append((z,y[:,-1].clone()))
        state=residual(block,state,y)
    return cache,initial,state


def choose(levels,positions,anchor,query,kind,beam,mask):
    if kind=='Marked':
        # Only the locations of '@' in completed remote blocks are visible.
        if mask is None or mask.shape!=levels[0].k.shape[:1]+(levels[0].k.size(1)*levels[0].size,):
            raise ValueError('require one marker mask per head')
        ranker=mask.float()*1e7+torch.arange(mask.size(1),device=mask.device)
        keys=ranker.unsqueeze(-1)
        levels=tree.build(keys,keys,leaf=32)
        query=torch.ones_like(query[:,:,:1])
    elif kind=='Shared':
        query=anchor
    elif kind not in ('Recent','Fresh'):
        raise ValueError(kind)
    return tree.descend(query,levels,tree.local_start(positions),
                        'Recent' if kind=='Recent' else 'Mean',beam)


def read(z,current,kind,mask=None,beam=4,parts=8,check=False):
    """Precomputed [T,B*H,3,D] and a fresh final row [B*H,3,D]."""
    t,h,_,d=z.shape
    if t%128 or beam<1 or beam>(t-256)//32 or parts not in (1,2,4,8,16):
        raise ValueError('unsupported configuration')
    q=current[:,:1]
    # The previous final KV never participates in this prediction.
    k,v=torch.cat((z[:-1,:,1:],current[None,:,1:]),dim=0).transpose(0,1).unbind(2)
    pos=torch.tensor([t-1],device=z.device)
    if kind=='AllFinal':
        y=F.scaled_dot_product_attention(q[None],k[None],v[None])[0,:,0]
        return y,None
    levels=tree.build(k,v,leaf=32//parts)
    route=choose(levels[parts.bit_length()-1:],pos,z[-32,:,0].unsqueeze(1),q,kind,beam,mask)
    win=route.winners[:,0]
    local=torch.arange(t-256,t,device=z.device)
    exact=(win.unsqueeze(-1)*32+torch.arange(32,device=z.device)).flatten(1)
    ids=torch.cat([local.expand(h,-1),exact],dim=1).unsqueeze(1)
    keys=[tree.take(k,ids)]
    values=[tree.take(v,ids)]
    weights=[k.new_zeros(ids.shape)]
    if check:
        assert (win>=0).all() and (exact<t-256).all()
        count=torch.zeros(h,t,device=z.device,dtype=torch.int32)
        count.scatter_add_(1,ids[:,0],torch.ones_like(ids[:,0],dtype=count.dtype))
    for node,ix in route.rejected:
        size=node.size//parts
        idx=(ix[...,None]*parts+torch.arange(parts,device=z.device)).flatten(-2)
        small=levels[(node.size//32).bit_length()-1]
        assert small.size==size
        keys.append(tree.take(small.k,idx))
        values.append(tree.take(small.v,idx))
        weights.append(k.new_full(idx.shape,math.log(size)).masked_fill(idx<0,-torch.inf))
        if check:
            addr=(idx[:,0,:,None]*size+torch.arange(size,device=z.device)).flatten(1)
            count.scatter_add_(1,addr.clamp_min(0),(addr>=0).to(count.dtype))
    if check:
        assert torch.all(count==1)
    score=(q[:,:,None]*torch.cat(keys,dim=2)).sum(-1)/math.sqrt(d)+torch.cat(weights,dim=2)
    y=(score.softmax(-1).unsqueeze(-1)*torch.cat(values,dim=2)).sum(2)
    return y[:,0],win


def last(model,x,cache,initial,kind,beam=4,parts=8,check=False):
    """Recompute all four question states with a common prefix."""
    states=initial
    routes=[]
    errs=[]
    mask=(x==64).repeat_interleave(4,dim=0) if kind=='Marked' else None
    for i,(layer,(z,ref)) in enumerate(zip(model.layers,cache,strict=True)):
        now=layer.qkv(layer.norm1(states)).reshape(-1,3,64)
        y,chosen=read(z,now,kind,mask,beam,parts,check)
        if chosen is not None:
            routes.append(chosen.reshape(len(x),4,-1))
        y=y.reshape(len(x),256)
        if check and kind=='Shared' and beam==4 and parts==8:
            errs.append(float((y-ref).abs().max()))
        states=residual(layer,states,y)
    return logits(model,states),torch.stack(routes,dim=1) if routes else None,errs
