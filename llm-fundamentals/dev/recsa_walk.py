"""Fused query-local descent for F415's eight-way chronological tree.

The input to this operation is the pre-rotation Q and a packed K/V
pyramid. One program walks one query/head. Only optional audit traces
survive between operations. Positions are ranks within each level.
"""
import torch
import triton
import triton.language as tl

from recsa_core import build, qkv, update


@triton.jit
def _walk(Q,K,V,Rot,Out,Trace,T:tl.constexpr,N:tl.constexpr,R:tl.constexpr,
          LEVELS:tl.constexpr,REPORT:tl.constexpr):
    query = tl.program_id(0)
    head = query // T
    pos = query % T
    d = tl.arange(0,32)
    slots = tl.arange(0,64)
    left = tl.load(Q + query*64 + d).to(tl.float32)
    right = tl.load(Q + query*64 + 32 + d).to(tl.float32)
    num0 = tl.full((32,),0.,tl.float32)
    num1 = tl.full((32,),0.,tl.float32)
    peak = -1.e30
    denom = 0.
    ids = slots
    for level in tl.static_range(LEVELS-1,-1,-1):
        block = 1 << (3*level)
        start = 0
        for parent in tl.static_range(level):
            start += (T + (1 << (3*parent))-1)//((1 << (3*parent)))
        now = pos // block
        valid = ids <= now
        count = tl.sum(valid.to(tl.int32),0)
        dist = tl.maximum(count-1-slots,0)
        cc = tl.load(Rot + dist[:,None]*32 + d[None,:])
        ss = tl.load(Rot + (R+dist[:,None])*32 + d[None,:])
        index = (head*N + start + tl.where(valid,ids,0))[:,None]*64 + d[None,:]
        a = tl.load(K+index)
        b = tl.load(K+index+32)
        dot = (left[None,:]*cc-right[None,:]*ss)*a + (left[None,:]*ss+right[None,:]*cc)*b
        logits = tl.sum(dot,1)*.125
        if level > 0:
            rank = tl.where(valid,tl.where(ids==now,1.e30,logits),-float('inf'))
            cutoff = tl.min(tl.topk(rank,8),0)
            strong = rank > cutoff
            tied = rank == cutoff
            need = 8-tl.sum(strong.to(tl.int32),0)
            selected = valid & (strong | (tied & (tl.cumsum(tied.to(tl.int32),0)<=need)))
            keep = valid & (~selected)
            parents = tl.sort(tl.where(selected,ids,T))
            if REPORT:
                address = ((query*(LEVELS-1)+LEVELS-1-level)*8)+slots
                tl.store(Trace+address,parents,slots<8)
            ids = tl.gather(parents,slots//8,axis=0)*8+(slots%8)
        else:
            keep = valid
        best = tl.maximum(peak,tl.max(tl.where(keep,logits,-1.e30),0))
        old = tl.exp(peak-best)
        w = tl.exp(tl.where(keep,logits-best,-float('inf')))
        denom = denom*old + tl.sum(w,0)
        num0 = num0*old + tl.sum(w[:,None]*tl.load(V+index).to(tl.float32),0)
        num1 = num1*old + tl.sum(w[:,None]*tl.load(V+index+32).to(tl.float32),0)
        peak = best
    tl.store(Out+query*64+d,num0/denom)
    tl.store(Out+query*64+32+d,num1/denom)


def walk(q,keys,values,rot,trace=False):
    assert not torch.is_grad_enabled() or not q.requires_grad
    q = q.contiguous()
    rot = rot.contiguous()
    b,h,n,d = q.shape
    assert d==64 and rot.shape[1]>=min(n,64) and rot.shape[2]==32
    depth = len(keys)
    assert depth==len(values) and keys[-1].shape[-2]<=64
    key = torch.cat(keys,dim=-2)
    value = torch.cat(values,dim=-2)
    out = torch.empty_like(q,dtype=value.dtype)
    tr = torch.empty((b,h,n,depth-1,8),device=q.device,dtype=torch.int32) if trace else None
    _walk[(b*h*n,)](q,key,value,rot,out,tr,n,key.size(-2),rot.size(1),depth,trace,num_warps=4)
    return out,tr


def fused(q,key,value,rot,pool,trace=False):
    ks,vs,_ = build(key,value,pool,8,8)
    return walk(q,ks,vs,rot,trace)


def hidden(model,ids,pools):
    x = model.table(ids)
    for layer, pool in zip(model.layers,pools,strict=True):
        q,k,v = qkv(layer,x)
        h,_ = fused(q,k,v,model.rot,pool)
        x = update(layer,x,h)
    return model.norm(x)
