"""F244. BF16 page attention, saving only the pooled scores Key4 needs.

Use FP32 accumulators, including the unrounded output and normalizer
that cross the boundary between the attention and correction kernels.
"""
from contextlib import contextmanager
from functools import lru_cache
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
import triton
import triton.language as tl

import forest_attention as tree

B = tree.B
ARMS = ('Dense','Recent','Key4')


@triton.jit
def _pages(X,Heap,Y,LogZ,Scores,Ids,Levels,Lengths,Counts,Offsets,
           G: tl.constexpr, S: tl.constexpr, SAVE: tl.constexpr):
    # Two query tiles per current page and head. Process the current
    # page first so that every query has a nonempty causal contribution.
    program = tl.program_id(0)
    block = program//(2*G)
    h = (program//2)%G
    i = (program%2)*64+tl.arange(0,64)
    j = tl.arange(0,128)
    d = tl.arange(0,64)
    row = (block*128+i)*G+h
    q = tl.load(X+row[:,None]*192+d[None,:])
    m = tl.full((64,),-float('inf'),tl.float32)
    denom = tl.full((64,),0.,tl.float32)
    acc = tl.full((64,64),0.,tl.float32)
    length = tl.load(Lengths+block)
    if SAVE:
        n = tl.load(Counts+block)
        start = tl.load(Offsets+block)*128*G
    for s in range(length):
        pos = block*S+s
        page = tl.load(Ids+pos)
        level = tl.load(Levels+pos)
        kpos = ((128*page+j[:,None])*G+h)*128+d[None,:]
        k = tl.load(Heap+kpos)
        v = tl.load(Heap+kpos+64)
        score = tl.dot(q,tl.trans(k))
        if SAVE:
            if level>0:
                # Scores are packed by eligible row, before the count bias.
                slot = start+(h*128+i[:,None])*n+(s-1)*128+j[None,:]
                tl.store(Scores+slot,score)
        bits = score*0.18033688011112042 + level  # log2(e) / sqrt(64)
        if s==0:
            bits = tl.where(i[:,None]>=j[None,:],bits,-float('inf'))
        peak = tl.maximum(m,tl.max(bits,axis=1))
        alpha = tl.exp2(m-peak)
        p = tl.exp2(bits-peak[:,None])
        denom = denom*alpha + tl.sum(p,axis=1)
        acc = tl.dot(p.to(tl.bfloat16),v,acc*alpha[:,None])
        m = peak
    tl.store(Y+row[:,None]*64+d[None,:],acc/denom[:,None])
    if SAVE:
        tl.store(LogZ+row,(m+tl.log2(denom))*0.6931471805599453)


@triton.jit
def _paths(X,Heap,Y,LogZ,Scores,Ids,Levels,Counts,Offsets,Trace,
           G: tl.constexpr, S: tl.constexpr, R: tl.constexpr, DEPTH: tl.constexpr,
           RECORD: tl.constexpr):
    # This kernel is only used on layer four with four previous local pages.
    # The first compressed vote appears at block seven.
    p = tl.program_id(0)
    row = p+7*128*G
    block = row//(128*G)
    h = row%G
    i = (row//G)%128
    n = tl.load(Counts+block)
    start = tl.load(Offsets+block)*128*G + (h*128+i)*n
    ix = tl.arange(0,R)
    rank = tl.arange(0,4)
    d = tl.arange(0,64)
    z = tl.load(Scores+start+ix,mask=ix<n,other=-float('inf'))
    picks = tl.full((4,),0,tl.int32)
    best = tl.full((4,),0.,tl.float32)
    for j in tl.static_range(4):
        peak,where = tl.max(z,0,return_indices=True)
        picks = tl.where(rank==j,where,picks)
        best = tl.where(rank==j,peak*.125,best)
        z = tl.where(ix==where,-float('inf'),z)
    pos = block*S+1+picks//128
    code = 128*tl.load(Ids+pos)+picks%128
    width = 1<<tl.load(Levels+pos)
    if RECORD:
        tl.store(Trace+(row*4+rank)*2,code)
    log_z = tl.load(LogZ+row)
    q = tl.load(X+row*192+d).to(tl.float32)
    weight = tl.exp(best-log_z)*width
    value = tl.load(Heap+(code[:,None]*G+h)*128+64+d[None,:]).to(tl.float32)
    correction = -weight[:,None]*value
    mass = -weight
    for _ in tl.static_range(DEPTH):
        active = width>1
        half = width>>1
        left = tl.where(active,2*code,code)
        right = tl.where(active,left+1,code)
        ka = tl.load(Heap+(left[:,None]*G+h)*128+d[None,:],
                     mask=active[:,None],other=0.).to(tl.float32)
        kb = tl.load(Heap+(right[:,None]*G+h)*128+d[None,:],
                     mask=active[:,None],other=0.).to(tl.float32)
        a = tl.sum(ka*q[None,:],axis=1)*.125
        b = tl.sum(kb*q[None,:],axis=1)*.125
        go = b>a
        sibling = tl.where(go,left,right)
        v = tl.load(Heap+(sibling[:,None]*G+h)*128+64+d[None,:],
                    mask=active[:,None],other=0.).to(tl.float32)
        w = tl.exp(tl.where(go,a,b)-log_z)*half
        mass += w
        correction += w[:,None]*v
        best = tl.where(active,tl.where(go,b,a),best)
        width = tl.where(active,half,width)
        code = tl.where(go,right,left)
    if RECORD:
        tl.store(Trace+(row*4+rank)*2+1,code)
    v = tl.load(Heap+(code[:,None]*G+h)*128+64+d[None,:]).to(tl.float32)
    w = tl.exp(best-log_z)
    correction += w[:,None]*v
    mass += w
    out = Y+row*64+d
    tl.store(out,(tl.load(out)+tl.sum(correction,0))/(1.+tl.sum(mass,0)))


def layout(t,prior):
    """Page 0 of each query row is current. Then the older prefix in order."""
    if t<8*B or t&(t-1) or t>32768 or prior not in (1,4):
        raise ValueError((t,prior))
    blocks = t//B
    slots = prior+1+(blocks-prior-1).bit_length()
    ids,levels = np.zeros((2,blocks,slots),np.int32)
    lengths,counts,offsets = np.zeros((3,blocks),np.int32)
    offset = 0
    for j in range(blocks):
        n = max(0,j-prior)
        row = [(0,j)]+tree.cover(n,'Recent')+[(0,i) for i in range(n,j)]
        lengths[j] = len(row)
        offsets[j] = offset
        for s,(level,k) in enumerate(row):
            ids[j,s] = (blocks>>level)+k
            levels[j,s] = level
            if level:
                assert counts[j]==B*(s-1)
                counts[j] += B
        offset += int(counts[j])
    return ids,levels,lengths,counts,offsets


@lru_cache(maxsize=20)
def geometry(t,prior,device):
    arrays = layout(t,prior)
    _,levels,_,counts,_ = arrays
    total = int(counts.sum())*B
    limit = triton.next_power_of_2(int(counts.max()))
    depth = int(levels.max())
    return total,limit,depth,*(torch.tensor(v,device=device) for v in arrays)


def attend(z,prior,refine=False,record=None):
    b,t,h,_,d = z.shape
    assert z.is_cuda and z.dtype==torch.bfloat16 and h==4 and d==64
    assert not refine or prior==4
    total,limit,depth,ids,levels,lengths,counts,offsets = geometry(t,prior,z.device)
    group = b*h
    x = z.transpose(0,1).reshape(t,group,3,d).contiguous()
    nodes = tuple(tree.levels(x[:,:,1:].reshape(t//B,B,group,2,d)))
    heap = torch.cat((nodes[0][:1],*reversed(nodes)))
    y = torch.empty((t,group,64),device=z.device,dtype=torch.float32 if refine else z.dtype)
    if refine:
        scores = y.new_empty(total*group)
        lse = y.new_empty(t*group)
    else:
        scores,lse = None,None
    _pages[(t//B*group*2,)](x,heap,y,lse,scores,ids,levels,lengths,counts,offsets,
                            group,ids.shape[1],refine,num_warps=4,num_stages=2)
    if refine:
        trace = ids.new_zeros((t,group,4,2)) if record is not None else None
        _paths[((t-7*B)*group,)](x,heap,y,lse,scores,ids,levels,counts,offsets,trace,
                                 group,ids.shape[1],limit,depth,record is not None,num_warps=1)
        if record is not None:
            record['paths'] = trace
        y = y.to(z.dtype)
    return y.view(t,b,256).transpose(0,1)


def layer(self,x,kind):
    assert kind=='dense'
    z = self.qkv(self.norm1(x)).unflatten(-1,(4,3,64))
    y = attend(z,self.prior,self.refine,self.record)
    x = x+self.out(y)
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(model,arm,record=None):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=='Dense':
        return tree.install(model,'Dense')
    for i,block in enumerate(model.layers):
        block.prior = 4 if i==3 else 1
        block.refine = i==3 and arm=='Key4'
        block.record = record
        block.forward = MethodType(layer,block)
    return model


@contextmanager
def precision():
    # The only SDPA calls inside this context are Dense. A disabled
    # Flash backend must fail rather than silently changing the control.
    with (sdpa_kernel(SDPBackend.FLASH_ATTENTION),
          torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False)):
        yield
