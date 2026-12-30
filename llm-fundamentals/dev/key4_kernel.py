"""F240. Full-prompt Key4 using an on-device binary heap of immutable K/V.

The weighted Recent read supplies a base output and log normalizer.
A query replaces four disjoint parents by the siblings along four
paths and the four terminal leaves. No target address is supplied.
"""
from functools import lru_cache
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

import forest_attention as tree

B = tree.B


@triton.jit
def _refine(Q, Scores, Heap, Y, LogZ, Count, Codes, Widths, Trace,
            GROUP: tl.constexpr, COLS: tl.constexpr, DEPTH: tl.constexpr,
            SB: tl.constexpr, SH: tl.constexpr, ST: tl.constexpr, RECORD: tl.constexpr):
    # One program per query and head, skipping the first two all-exact rows
    # of the remote cover. Each page has 128 query positions.
    p = tl.program_id(0)
    r = p + 2*GROUP*128
    page = r // (GROUP*128)
    head = (r // 128) % GROUP
    ix = tl.arange(0,COLS)
    rank = tl.arange(0,4)
    d = tl.arange(0,64)
    eligible = tl.load(Count+page)
    z = tl.load(Scores+p*COLS+ix, mask=ix<eligible, other=-float('inf'))
    picks = tl.full((4,),0,tl.int32)
    best = tl.full((4,),0.,tl.float32)
    for j in tl.static_range(4):
        peak, where = tl.max(z,0,return_indices=True)
        picks = tl.where(rank==j, where, picks)
        best = tl.where(rank==j, peak*.125, best)
        z = tl.where(ix==where,-float('inf'),z)
    address = tl.load(Codes+page*COLS+picks)
    width = tl.load(Widths+page*COLS+picks)
    if RECORD:
        tl.store(Trace+p*4+rank,width)
    q = tl.load(Q+r*64+d)
    log_z = tl.load(LogZ+r)
    weight = tl.exp(best-log_z)*width
    value = tl.load(Heap+(address[:,None]*GROUP+head)*128+64+d[None,:])
    correction = -weight[:,None]*value
    mass = -weight
    for _ in tl.static_range(DEPTH):
        active = width>1
        half = width >> 1
        # Padding never probes a new key. Both children exist if active.
        left = tl.where(active,address*2,address)
        right = tl.where(active,left+1,address)
        ka = tl.load(Heap+(left[:,None]*GROUP+head)*128+d[None,:],
                     mask=active[:,None], other=0.)
        kb = tl.load(Heap+(right[:,None]*GROUP+head)*128+d[None,:],
                     mask=active[:,None], other=0.)
        a = tl.sum(ka*q[None,:],axis=1)*.125
        b = tl.sum(kb*q[None,:],axis=1)*.125
        go = b>a
        sibling = tl.where(go,left,right)
        v = tl.load(Heap+(sibling[:,None]*GROUP+head)*128+64+d[None,:],
                    mask=active[:,None],other=0.)
        w = tl.exp(tl.where(go,a,b)-log_z)*half
        mass += w
        correction += w[:,None]*v
        best = tl.where(active,tl.where(go,b,a),best)
        width = tl.where(active,half,width)
        address = tl.where(go,right,left)
    leaf = tl.load(Heap+(address[:,None]*GROUP+head)*128+64+d[None,:])
    w = tl.exp(best-log_z)
    correction += w[:,None]*leaf
    mass += w
    out = Y + page*SB + head*SH + (r%128)*ST + d
    val = (tl.load(out)+tl.sum(correction,0))/(1.+tl.sum(mass,0))
    tl.store(out,val)


def layout(t):
    """Heap slot (T + start) >> level. A parent i has children 2i and 2i+1."""
    if t<B*8 or t&(t-1):
        raise ValueError('use a power of two of at least eight pages')
    blocks = t//B
    n = blocks-5
    rows = [tree.cover(j,'Recent') for j in range(1,n+1)]
    ids = np.zeros((n,n.bit_length()),dtype=np.int32)
    rank = np.array([B*sum(l>0 for l,i in row) for row in rows],np.int32)
    columns = triton.next_power_of_2(int(rank.max()))
    codes = np.zeros((n,columns),np.int32)
    widths = np.zeros_like(codes)
    for j,row in enumerate(rows):
        for k,(level,index) in enumerate(row):
            pos = (blocks>>level)+index
            ids[j,k] = pos
            if level>0:
                assert (k+1)*B<=rank[j]
                section = slice(k*B,(k+1)*B)
                codes[j,section] = pos*B+np.arange(B)
                widths[j,section] = 1<<level
        assert (rank[j]==0 if j<2 else rank[j]>=B)
    return ids,rank,codes,widths


@lru_cache(maxsize=2)
def geometry(t,device):
    ids,rank,codes,widths = layout(t)
    depth = int(widths.max()).bit_length()-1
    idx = torch.tensor(ids.reshape(-1),device=device)
    return idx,depth,*(torch.tensor(v,device=device) for v in (rank,codes,widths))


def attend(z,warps,trace=None):
    """Read every token. z is the final layer's normalized [batch,T,H,3,D]."""
    b,t,h,_,d = z.shape
    assert z.is_cuda and z.dtype==torch.float32 and h==4 and d==64
    first,n = tree.fold.shape(t,4)
    group = b*h
    early = tree.fold.crossed.attend(z[:,:first],'dense')
    ids,depth,count,codes,widths = geometry(t,z.device)
    _,bias = tree.geometry(n,first,'Recent',z.dtype,z.device)
    x = z.transpose(0,1).reshape(t,group,3,d)
    kv = x[:,:,1:]
    levels = tuple(tree.levels(kv.reshape(t//B,B,group,2,d)))
    # One dummy page precedes the top level. Heap addresses count entries.
    heap = torch.cat((levels[0][:1],*reversed(levels)))
    history = heap.index_select(0,ids).view(n,-1,group,2,d)
    local = kv[B:].unfold(0,first,B).movedim(-1,1)
    k,v = torch.cat((history,local),1).transpose(1,2).unbind(3)
    q = x[first:,:,0].reshape(n,B,group,d).transpose(1,2).contiguous()
    y,lse,_,_ = torch._scaled_dot_product_efficient_attention(
        q,k,v,bias.expand(-1,group,-1,-1),True)
    assert y.stride(3)==1 and lse.shape==(n,group,B)
    cols = codes.shape[1]
    scores = q[2:] @ k[2:,:,:cols].transpose(-1,-2)
    assert scores.is_contiguous() and heap.is_contiguous()
    size = (n-2)*group*B
    if trace is None:
        record = None
    else:
        record = count.new_empty((size,4))
        trace.append(record)
    _refine[(size,)](q,scores,heap,y,lse.contiguous(),count,codes,widths,record,
                     group,cols,depth,*y.stride()[:3],trace is not None,num_warps=warps)
    return torch.cat((early,y.transpose(1,2).reshape(n*B,b,h*d).transpose(0,1)),1)


def layer(self,x,kind):
    assert kind=='dense'
    z = self.qkv(self.norm1(x)).unflatten(-1,(4,3,64))
    x = x+self.out(attend(z,self.key_warps,self.trace))
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(m,arm,warps=1,trace=None):
    if arm!='Key4':
        return tree.install(m,arm)
    tree.install(m,'Recent')
    last = m.layers[-1]
    last.key_warps,last.trace = warps,trace
    last.forward = MethodType(layer,last)
    return m
