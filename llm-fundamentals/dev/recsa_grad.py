"""Differentiate F423 on its recorded path, treating the discrete choices as constants."""
import torch
import triton
import triton.language as tl
import recsa_core as core
from recsa_walk import _walk


@triton.jit
def _branch(Trace,Rot,K,left,right,query,T:tl.constexpr,N:tl.constexpr,R:tl.constexpr,
            L:tl.constexpr,LEVEL:tl.constexpr):
    head = query // T
    pos = query % T
    slots = tl.arange(0,64)
    d = tl.arange(0,32)
    top = (query*(L-1)+L-1-LEVEL)*8
    if LEVEL == L-1:
        ids = slots
    else:
        ids = tl.load(Trace+top-8+slots//8)*8+slots%8
    valid = ids <= pos // (1 << (3*LEVEL))
    if LEVEL > 0:
        selected = tl.load(Trace+top+tl.arange(0,8))
        opened = tl.sum((ids[:,None] == selected[None,:]).to(tl.int32),1)>0
        keep = valid & ~opened
    else:
        keep = valid
    dist = tl.maximum(tl.sum(valid.to(tl.int32),0)-1-slots,0)
    cc = tl.load(Rot+dist[:,None]*32+d[None,:])
    ss = tl.load(Rot+(R+dist[:,None])*32+d[None,:])
    start = 0
    for j in tl.static_range(LEVEL):
        start += (T+(1 << (3*j))-1)//(1 << (3*j))
    addr = (head*N + start + tl.where(keep,ids,0))[:,None]*64+d[None,:]
    a = tl.load(K+addr)
    b = tl.load(K+addr+32)
    l = left[None,:]*cc-right[None,:]*ss
    r = left[None,:]*ss+right[None,:]*cc
    dot = tl.sum(l*a+r*b,1)*.125
    return keep,tl.where(keep,dot,-1.e30),addr,a,b,l,r,cc,ss


@triton.jit
def _back(Q,K,V,Rot,Trace,Out,DOut,DQ,DK,DV,
          T:tl.constexpr,N:tl.constexpr,R:tl.constexpr,L:tl.constexpr):
    query = tl.program_id(0)
    d = tl.arange(0,32)
    offset = query*64+d
    left = tl.load(Q+offset)
    right = tl.load(Q+offset+32)
    peak = -1.e30
    denom = 0.
    for level in tl.static_range(L-1,-1,-1):
        mask,logits,_,_,_,_,_,_,_ = _branch(Trace,Rot,K,left,right,query,T,N,R,L,level)
        best = tl.maximum(peak,tl.max(logits,0))
        denom = denom*tl.exp(peak-best) + tl.sum(tl.where(mask,tl.exp(logits-best),0.),0)
        peak = best
    u = tl.load(DOut+offset).to(tl.float32)
    v = tl.load(DOut+offset+32).to(tl.float32)
    center = tl.sum(u*tl.load(Out+offset)+v*tl.load(Out+offset+32),0)
    x = tl.full((32,),0.,tl.float32)
    y = tl.full((32,),0.,tl.float32)
    for level in tl.static_range(L-1,-1,-1):
        mask,s,addr,a,b,l,r,cc,ss = _branch(Trace,Rot,K,left,right,query,T,N,R,L,level)
        w = tl.where(mask,tl.exp(s-peak)/denom,0.)
        dw = tl.sum(tl.load(V+addr).to(tl.float32)*u[None,:]+
                    tl.load(V+addr+32).to(tl.float32)*v[None,:],1)
        ds = (w*(dw-center)*.125)[:,None]
        x += tl.sum(ds*(a*cc+b*ss),0)
        y += tl.sum(ds*(b*cc-a*ss),0)
        tl.atomic_add(DK+addr,ds*l,mask[:,None],sem='relaxed')
        tl.atomic_add(DK+addr+32,ds*r,mask[:,None],sem='relaxed')
        tl.atomic_add(DV+addr,w[:,None]*u[None,:],mask[:,None],sem='relaxed')
        tl.atomic_add(DV+addr+32,w[:,None]*v[None,:],mask[:,None],sem='relaxed')
    tl.store(DQ+offset,x)
    tl.store(DQ+offset+32,y)


class Paths(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,rot,levels):
        b,h,t,d = q.shape
        assert d==64 and q.dtype==k.dtype==rot.dtype==torch.float32
        assert all(x.is_contiguous() and x.is_cuda for x in (q,k,v,rot))
        assert k.shape==v.shape and rot.shape[1]>=min(64,t) and rot.size(2)==32
        assert b*h*k.size(-2)*d<2**31
        y = torch.empty_like(q)
        trace = torch.empty(b,h,t,levels-1,8,device=q.device,dtype=torch.int32)
        _walk[(b*h*t,)](q,k,v,rot,y,trace,t,k.size(-2),rot.size(1),levels,True,num_warps=4)
        ctx.save_for_backward(q,k,v,rot,trace,y)
        ctx.mark_non_differentiable(trace)
        return y.to(v.dtype),trace

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy,_):
        q,k,v,rot,trace,y = ctx.saved_tensors
        b,h,t,_ = q.shape
        dq = torch.empty_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(k)
        _back[(b*h*t,)](q,k,v,rot,trace,y,dy.contiguous(),dq,dk,dv,
                        t,k.size(-2),rot.size(1),trace.size(-2)+1,num_warps=4)
        return dq,dk,dv.to(v.dtype),None,None


def apply(q,keys,values,rot):
    assert keys[-1].size(-2)<=64
    return Paths.apply(q.contiguous(),torch.cat(keys,-2),torch.cat(values,-2),rot.contiguous(),len(keys))


def trainable(model,ids,pools):
    x = model.table(ids)
    for layer,pool in zip(model.layers,pools,strict=True):
        q,k,v = core.qkv(layer,x)
        ks,vs,_ = core.build(k,v,pool,8,8)
        h,_ = apply(q,ks,vs,model.rot)
        x = core.update(layer,x,h)
    return model.norm(x)
