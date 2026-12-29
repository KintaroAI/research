"""Two slots in each F161 interval, with optional per-head key tournaments.

F161 uses unit votes including its empty zeros. This preserves that choice.
Key compares child winners at each scale. Only approximation() below does
a brute force outlier scan, and never in a reader forward or backward pass.
"""
from functools import lru_cache
from random import Random
from types import MethodType

import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
import triton
import triton.language as tl

from crossed import BLOCK, HEAD

ARMS = ('Key', 'Tree2', 'TreeRandom')
RANDOM_SEED = 196


def _shape(qkv):
    if qkv.ndim == 3:
        qkv = qkv.unflatten(-1, (-1, 3, HEAD))
    if qkv.ndim != 5 or qkv.shape[-2:] != (3,HEAD):
        raise ValueError("Expected B × T × H × 3 × 64 normalized projections")
    if not qkv.shape[1] or qkv.shape[1] % BLOCK:
        raise ValueError("Pad to one or more complete 128-token blocks")
    return qkv


@lru_cache(maxsize=24)
@torch.inference_mode(False)
def _layout(m, h, device):
    """All interval indices are exclusive on the right. Invalid draws cost no RNG."""
    levels = (m-1).bit_length()
    i = torch.arange(m, device='cpu')[:,None]
    end = (i - (1 << torch.arange(levels+1, device='cpu'))).clamp_min(0)
    lo, hi = end[:,1:].contiguous(), end[:,:-1].contiguous()
    n = (hi-lo) * BLOCK
    rng = Random(RANDOM_SEED)
    bounds = zip((lo*BLOCK).flatten().tolist(), (hi*BLOCK).flatten().tolist(), strict=True)
    chosen = [rng.randrange(a,b) if a < b else -1 for a,b in bounds for _ in range(h)]
    ids = torch.tensor(chosen, device='cpu', dtype=torch.int32).view(m,levels,h)
    # Index a prefix table measured in 64-token halves.
    half = torch.stack((2*lo, lo+hi, 2*hi), -1)
    return tuple(x.to(device) for x in (lo, hi, n, ids, half))


def _totals(kv, lo, hi):
    dtype = torch.float64 if kv.dtype == torch.float64 else torch.float32
    blocks = kv.sum(2, dtype=dtype)
    prefix = torch.cat((torch.zeros_like(blocks[:,:1]), blocks.cumsum(1)),1)
    return prefix[:,hi] - prefix[:,lo]


def _take(kv, ids):
    """Gather one pair per head and interval. The caller masks absent entries."""
    b, m, _, h, _, d = kv.shape
    row = torch.arange(b,device=kv.device,dtype=torch.int32)[:,None,None,None]
    head = torch.arange(h,device=kv.device,dtype=torch.int32)
    offset = ((row*(m*BLOCK)+ids.clamp_min(0))*h + head)
    flat = kv.reshape(b*m*BLOCK*h, 2*d)
    return flat.index_select(0,offset.flatten()).view(*ids.shape,2,d)


@torch.no_grad()
def _torch_key(kv, totals, n):
    """Portable exact leaf plus hierarchical parent selection, for CPU and FP64."""
    b, m, _, h, _, d = kv.shape
    keys = kv[...,0,:].to(totals.dtype)
    z = (keys - keys.mean(2,True)).square().sum(-1).argmax(2)
    z = z + torch.arange(m,device=kv.device)[None,:,None]*BLOCK
    # Parent (i, 2s) joins (i-2s, s) on the left and (i-s, s)
    # on the right. Shift clipped children into their parent rows.
    missing = z.new_full(z.shape,-1)
    def shift(x, k):
        return torch.cat((missing[:,:k], x[:,:-k]),1) if k < m else missing
    levels = [shift(z,2)]
    for j in range(1,n.size(1)):
        stride = 1 << j
        left, right = shift(levels[-1],stride), shift(levels[-1],stride//2)
        mean = totals[:,:,j,:,0,:] / n[:,j].clamp_min(1)[None,:,None,None]
        def distance(i):
            pair = _take(kv,i.unsqueeze(2)).squeeze(2)
            return (pair[...,0,:]-mean).square().sum(-1)
        levels.append(torch.where((left >= 0) & (distance(left)>=distance(right)),left,right))
    return torch.stack(levels,2).int()


@triton.jit
def _leaf(QKV, IDS, M: tl.constexpr, L: tl.constexpr, H: tl.constexpr):
    # One CTA computes the 128-token leaf picked by (query block i, stride 1).
    p = tl.program_id(0)
    head, row = p % H, p // H
    i = row % M
    offset = row*L*H+head
    if i < 2:
        tl.store(IDS+offset, -1)
        return
    t = tl.arange(0,128)
    d = tl.arange(0,64)
    index = (((row-2)*128+t[:,None])*H+head)*192+d[None,:]
    k = tl.load(QKV+index).to(tl.float32)
    delta = k - (tl.sum(k,axis=0)/128)[None,:]
    distance = tl.sum(delta*delta,axis=1)
    pos = tl.argmax(distance,axis=0,tie_break_left=True)
    tl.store(IDS+offset,(i-2)*128+pos)


@triton.jit
def _merge(QKV, TOTALS, IDS, LEVEL, STRIDE, M: tl.constexpr,
           L: tl.constexpr, H: tl.constexpr):
    # Only read winners from the completed preceding level.
    p = tl.program_id(0)
    head, row = p % H, p // H
    i = row % M
    offset = (row*L + LEVEL)*H + head
    base = offset-H
    a = tl.load(IDS + base - STRIDE*L*H, mask=i>=STRIDE, other=-1)
    b = tl.load(IDS + base - (STRIDE//2)*L*H, mask=i>=STRIDE//2, other=-1)
    d = tl.arange(0,64)
    actual = tl.maximum(1,tl.minimum(STRIDE,i-STRIDE))
    mean = tl.load(TOTALS+offset*128+d) / (actual*128)
    origin = (row//M)*M*128
    left = tl.load(QKV+((origin+a)*H+head)*192+d, mask=a>=0, other=0.).to(tl.float32)-mean
    right = tl.load(QKV+((origin+b)*H+head)*192+d, mask=b>=0, other=0.).to(tl.float32)-mean
    take_left = (a>=0) & (tl.sum(left*left,axis=0)>=tl.sum(right*right,axis=0))
    tl.store(IDS+offset,tl.where(take_left,a,b))


@torch.no_grad()
def _key(kv, totals, n):
    b, m, _, h, _, _ = kv.shape
    levels = n.size(1)
    if not levels:
        return torch.empty(b,m,0,h,device=kv.device,dtype=torch.int32)
    if not kv.is_cuda or kv.dtype == torch.float64:
        return _torch_key(kv,totals,n)
    # kv points at the K,V subview of an interleaved contiguous Q,K,V projection.
    # The pointer is already advanced to the first key, with a 192-element head stride.
    ids = torch.empty(b,m,levels,h,device=kv.device,dtype=torch.int32)
    grid = (b*m*h,)
    _leaf[grid](kv,ids,m,levels,h,num_warps=4)
    totals = totals.contiguous()
    for j in range(1,levels):
        _merge[grid](kv,totals,ids,j,1<<j,m,levels,h,num_warps=1)
    return ids


def _ids(kv, arm, totals, layout):
    _, _, n, random, _ = layout
    if arm == 'Key':
        return _key(kv,totals,n)
    if arm == 'TreeRandom':
        return random[None].expand(kv.size(0),-1,-1,-1)
    raise ValueError("Only Key and TreeRandom select raw tokens")


@torch.no_grad()
def indices(qkv, arm='Key'):
    """Absolute winner IDs [B, blocks, levels, heads], or -1 for an absent interval."""
    qkv = _shape(qkv).contiguous()
    b,t,h,_,d = qkv.shape
    m = t//BLOCK
    kv = qkv.view(b,m,BLOCK,h,3,d)[...,1:,:]
    layout = _layout(m,h,kv.device)
    return _ids(kv,arm,_totals(kv,*layout[:2]),layout)


def _remote(kv, arm, erase):
    b,m,_,h,_,d = kv.shape
    levels = (m-1).bit_length()
    if erase or not levels:
        return kv.new_zeros((b,m,2*levels,h,2,d))
    layout = _layout(m,h,kv.device)
    lo,hi,n,_,half = layout
    if arm == 'Tree2':
        total = _totals(kv.view(b,2*m,BLOCK//2,h,2,d), half[:,:,:2], half[:,:,1:])
        return (total / (n.clamp_min(1)*.5)[None,:,:,None,None,None,None]).flatten(2,3).to(kv.dtype)
    total = _totals(kv,lo,hi)
    ids = _ids(kv,arm,total,layout)
    winner = _take(kv,ids).masked_fill((ids<0)[...,None,None],0)
    other = (total-winner) / (n-1).clamp_min(1)[None,:,:,None,None,None]
    return torch.stack((winner,other.to(kv.dtype)),3).flatten(2,3)


def attend(qkv, arm, erase=False):
    """Follow F161's exact local geometry and replace only its remote summaries."""
    if arm not in ARMS:
        raise ValueError(arm)
    qkv = _shape(qkv).contiguous()
    b,t,h,_,d = qkv.shape
    m = t//BLOCK
    x = qkv.view(b,m,BLOCK,h,3,d)
    q = x[...,0,:].reshape(b*m,BLOCK,h,d).transpose(1,2)
    kv = x[...,1:,:]
    previous = torch.cat((torch.zeros_like(kv[:,:1]),kv[:,:-1]),dim=1)
    packed = torch.cat((_remote(kv,arm,erase),previous,kv),dim=2)
    k,v = packed.flatten(0,1).transpose(1,2).unbind(3)
    y = F.scaled_dot_product_attention(q,k,v,attn_mask=causal_lower_right(BLOCK,k.size(2)))
    return y.transpose(1,2).reshape(b,t,h*d)


def _forward(layer,x,kind):
    if kind not in ('tree','local'):
        raise ValueError(kind)
    x = x + layer.out(attend(layer.qkv(layer.norm1(x)),layer.branch_arm,kind=='local'))
    return x + layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))


def install(model,arm):
    """Install after creating a full-width Tree reader and after every weight load.

    Weights alone do not specify the attention policy. Existing F161 incremental
    stream classes use the original one-slot reader. Use full attention calls
    to this instance, padded on the right to the configured context length.
    """
    if arm not in ARMS or model.kind!='tree' or model.arm!='Tree' or model.width!=256:
        raise ValueError('Expected a full-width Tree model and a new branch arm')
    model.branch_arm = arm
    for layer in model.layers:
        layer.branch_arm = arm
        layer.forward = MethodType(_forward,layer)
    return model


@torch.no_grad()
def approximation(qkv):
    """Offline only. Exhaustive reference for the fraction of global outliers retained."""
    qkv = _shape(qkv)
    actual = indices(qkv).cpu()
    keys = qkv[...,1,:].detach().cpu().double()
    b,m,levels,h = actual.shape
    rows = []
    for j in range(levels):
        stride = 1 << j
        ratios,exact,ties = [],0,0
        for i in range(stride+1,m):
            a,end = max(0,i-2*stride)*BLOCK,(i-stride)*BLOCK
            window = keys[:,a:end]
            d2 = (window-window.mean(1,True)).square().sum(-1)
            score,pick = d2.max(1)
            selected = actual[:,i,j].long()-a
            assert (selected>=0).all() and (selected<end-a).all()
            achieved = d2.gather(1,selected[:,None]).squeeze(1)
            ratios.append(torch.where(score>0,achieved/score,1.).flatten())
            exact += int((selected==pick).sum())
            ties += int(((d2==score[:,None]).sum(1)>1).sum())
        if ratios:
            ratios = torch.cat(ratios)
            rows.append(dict(stride=stride,count=len(ratios),exact=exact,ties=ties,
                             retained=float(ratios.mean()),minimum=float(ratios.min())))
    count = sum(x['count'] for x in rows)
    return dict(count=count,exact=sum(x['exact'] for x in rows),
                ties=sum(x['ties'] for x in rows),
                retained=sum(x['count']*x['retained'] for x in rows)/max(count,1),levels=rows)
