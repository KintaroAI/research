"""F230. Parallel evaluation of a binary forest of write-once KV blocks.

The topology depends only on time. A completed interval has one address
(level, index) and is reused by all later queries in the prompt. No query
can read a parent until its entire interval precedes the exact window.
"""
from functools import lru_cache
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

import fold_votes as fold

B = fold.B
TREES = ('Roots','Recent','Old')


def cover(blocks, arm):
    """The binary-counter roots, optionally split to a fixed budget."""
    if arm not in TREES or type(blocks) is not int or blocks<0:
        raise ValueError((blocks,arm))
    stack = []
    start = 0
    for level in reversed(range(blocks.bit_length())):
        size = 1 << level
        if size & blocks:
            stack.append((level,start >> level))
            start += size
    if arm=='Roots':
        return stack
    # Depth first from the chosen edge, retiring each leaf once.
    budget = blocks.bit_length()-len(stack)
    if arm=='Old':
        stack.reverse()
    done = []
    while stack:
        level,i = stack.pop()
        if level and budget:
            children = [(level-1,2*i),(level-1,2*i+1)]
            stack.extend(children if arm=='Recent' else reversed(children))
            budget -= 1
        else:
            done.append((level,i))
    assert budget==0
    return done if arm=='Old' else done[::-1]


def levels(x):
    """Full 128-row leaves. Preserve child tensors when constructing parents."""
    if not len(x) or x.shape[1]!=B:
        raise ValueError(x.shape)
    yield x
    while len(x)>1:
        # Discard only the unpaired tail of this reduction, never the old node.
        n = len(x)//2
        x = x[:2*n].reshape(n,B,2,*x.shape[2:]).mean(2)
        yield x


def layout(n, arm):
    if n<=0:
        raise ValueError(n)
    # A row of n old blocks has at most bit_length(n) roots. Equal padding
    # for the three arms keeps the attention rectangles the same.
    depth = n.bit_length()
    offsets = np.cumsum([0]+[n >> i for i in range(depth-1)])
    index = np.zeros((n,depth),np.int32)
    width = np.zeros((n,depth),np.int32)
    for end in range(1,n+1):
        for j,(level,i) in enumerate(cover(end,arm)):
            index[end-1,j] = offsets[level]+i
            width[end-1,j] = 1 << level
    return index,width


@lru_cache(maxsize=2)
@torch.inference_mode(False)
def geometry(n, first, arm, dtype, device):
    index,width = layout(n,arm)
    bias = torch.zeros((n,1,B,first+width.shape[1]*B),device=device,dtype=dtype)
    mass = torch.tensor(width,device=device,dtype=dtype).log().repeat_interleave(B,1)
    bias[...,:-first] = mass[:,None,None,:]
    bias[...,-B:] = bias.new_full((B,B),-torch.inf).triu_(1)
    return torch.tensor(index.reshape(-1),device=device),bias


def attend(qkv, prior, arm):
    """Same local path and batch convention as F220. Build all levels once."""
    z = fold.offset._shape(qkv)
    b,t,h,_,d = z.shape
    first,n = fold.shape(t,prior)
    early = fold.crossed.attend(z[:,:first],'dense')
    if not n:
        return early
    index,bias = geometry(n,first,arm,z.dtype,z.device)
    x = z.transpose(0,1).reshape(t,b*h,3,d)
    kv = x[:,:,1:]
    archive = torch.cat(tuple(levels(kv[:n*B].reshape(n,B,b*h,2,d))))
    history = archive.index_select(0,index).view(n,-1,b*h,2,d)
    local = kv[B:].unfold(0,first,B).movedim(-1,1)
    k,v = torch.cat((history,local),1).transpose(1,2).unbind(3)
    q = x[first:,:,0].reshape(n,B,b*h,d).transpose(1,2)
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
    return torch.cat((early,y.transpose(1,2).reshape(n*B,b,h*d).transpose(0,1)),1)


def layer(self,x,kind):
    assert kind=='dense'
    z = self.qkv(self.norm1(x))
    x = x + self.out(attend(z,self.forest_prior,self.forest_arm))
    return x + self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(m,arm):
    if arm not in TREES:
        return fold.install(m,arm)
    assert len(m.layers)==4 and m.kind=='dense'
    for block,w in zip(m.layers,fold.offset.WIDE,strict=True):
        block.forest_prior,block.forest_arm = w,arm
        block.forward = MethodType(layer,block)
    return m


def cost(t,w,arm):
    first,n = fold.shape(t,w)
    if not n:
        return dict(legal=t*(t+1)//2,rectangles=t*t,nodes=0,remote=0)
    _,width = layout(n,arm)
    nodes = sum(n>>i for i in range(n.bit_length()))
    local = fold.local_span.cost(t,w)['causal_slots']
    live = int((width>0).sum())*B*B
    return dict(legal=local+live,rectangles=first*first+n*B*(first+B*width.shape[1]),
                nodes=nodes,remote=live)


def work(t,arm):
    one,four = [cost(t,w,arm) for w in (1,4)]
    return {k:3*one[k]+four[k] for k in one}
