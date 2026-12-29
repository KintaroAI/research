"""F215. Exact F210 Wide4 windows plus eight query-independent older votes.

Use install(model, 'MeanLog'), install(model, 'First', layers=(1,)) or
install(model, 'ZeroLog', layers=(4,)). Wide4 and Dense restore the controls.
The frozen reader's own Q/K normalization hooks still run before this code.
"""
from types import MethodType

import torch
from torch.nn import functional as F

import crossed
import local_span


BLOCK, HEAD = crossed.BLOCK, crossed.HEAD
SLOTS = 8
UNIT = BLOCK // SLOTS
WIDE = (1,1,1,4)
MODES = ('First','Recent','Middle','Zero','Mean',
         'FirstLog','RecentLog','MiddleLog','ZeroLog','MeanLog')
ARMS = ('Dense','Wide4') + MODES


def _shape(z):
    if z.ndim == 3:
        if z.size(2) % (3*HEAD):
            raise ValueError('expected a multiple of 192 projected channels')
        z = z.unflatten(-1,(-1,3,HEAD))
    if z.ndim != 5 or z.size(3) != 3 or min(z.shape) < 1:
        raise ValueError('expected [batch,T,heads,3,d]')
    return z


def _geometry(t,prior):
    if type(prior) is not int or prior < 0 or type(t) is not int or t < 1:
        raise ValueError('expected a positive length and nonnegative prior')
    # The first prior+1 blocks have no older range at any query.
    offset = min(t,(prior+1)*BLOCK)
    full,tail = divmod(t-offset,BLOCK)
    return offset,full,tail


def _remote(kv, n, arm):
    """kv is [time,batch*heads,2,d]. Row j covers [0,128*(j+1))."""
    kind = arm.removesuffix('Log')
    if kind not in ('First','Recent','Middle','Zero','Mean'):
        raise ValueError(arm)
    count = torch.arange(1,n+1,device=kv.device,dtype=torch.int64)
    if kind == 'First':
        remote = kv[:SLOTS].unsqueeze(0).expand(n,-1,-1,-1,-1)
    elif kind == 'Recent':
        remote = kv[:n*BLOCK].reshape(n,BLOCK,*kv.shape[1:])[:,-SLOTS:]
    elif kind == 'Middle':
        # Every interval has even length. Take floor((start+end)/2).
        odd = torch.arange(1,2*SLOTS,2,device=kv.device)
        ids = count[:,None]*odd[None,:]*(UNIT//2)
        remote = kv.index_select(0,ids.flatten()).view(n,SLOTS,*kv.shape[1:])
    elif kind == 'Zero':
        # An intentional control only for nonempty older regions.
        remote = kv.new_zeros((n,SLOTS,*kv.shape[1:]))
    else:
        # Boundaries are multiples of 16 records. Reduce into 16-row tiles
        # before the prefix scan and read just nine endpoints per old prefix.
        dtype = torch.float64 if kv.dtype == torch.float64 else torch.float32
        tiles = kv[:n*BLOCK].reshape(n*SLOTS,UNIT,*kv.shape[1:]).sum(1,dtype=dtype)
        prefix = torch.cat((tiles.new_zeros((1,*tiles.shape[1:])),tiles.cumsum(0)),0)
        ids = count[:,None]*torch.arange(SLOTS+1,device=kv.device)[None,:]
        ends = prefix.index_select(0,ids.flatten()).view(n,SLOTS+1,*kv.shape[1:])
        remote = ((ends[:,1:]-ends[:,:-1])/(count*UNIT)[:,None,None,None,None]).to(kv.dtype)
    # A counted group represents count*16 old tokens. FirstLog, RecentLog and ZeroLog
    # deliberately preserve only the nominal mass with substitute payloads.
    logs = None
    if arm.endswith('Log'):
        logs = (count*UNIT).to(torch.float64 if kv.dtype == torch.float64 else torch.float32).log()
    return remote,logs


def _read(q, kv, remote, logs):
    """q [windows,query length,batch*heads,d], kv and remote add a K/V axis."""
    n,size,bh,d = q.shape
    k,v = torch.cat((remote,kv),1).transpose(1,2).unbind(3)
    # FP32 eager SDPA with a broadcast head dimension. The last square of
    # the rectangle is causal. All preceding keys are legal at every row.
    width = k.size(-2)
    bias = q.new_zeros((n if logs is not None else 1,1,size,width))
    bias[..., -size:] = q.new_full((size,size),-torch.inf).triu_(1)
    if logs is not None:
        bias[..., :SLOTS] = logs[:,None,None,None]
    y = F.scaled_dot_product_attention(q.transpose(1,2),k,v,attn_mask=bias)
    return y.transpose(1,2).reshape(n*size,bh,d)


def attend(qkv, prior, arm):
    """[B,T,H,3,D] or [B,T,3*H*64] -> [B,T,H*D]. Offsets in original time.

    For query i and cut = max(0,(i//128-prior)*128), the local interval
    is [cut,i] exactly. Add eight votes from [0,cut) only if cut > 0.
    """
    z = _shape(qkv)
    b,t,h,_,d = z.shape
    first,full,tail = _geometry(t,prior)
    if arm == 'Dense':
        return crossed.attend(z,'dense')
    if arm == 'Wide4':
        return local_span.span(z,prior)
    if arm not in MODES:
        raise ValueError(arm)
    prefix = crossed.attend(z[:,:first],'dense')
    n = full+int(tail>0)
    if n == 0:
        return prefix
    # Rows become independent heads. This keeps one bias per block rather
    # than one per row/head and avoids mixing data across the batch.
    x = z.transpose(0,1).reshape(t,b*h,3,d)
    q,kv = x[:,:,0],x[:,:,1:]
    remote,logs = _remote(kv,n,arm)
    parts = [prefix]
    end = first+full*BLOCK
    if full:
        # Body row j starts at (prior+1+j)*128. The exact local interval
        # starts at (j+1)*128. The first complete old packet is disjoint.
        local = kv[BLOCK:end].unfold(0,first,BLOCK).movedim(-1,1)
        queries = q[first:end].view(full,BLOCK,b*h,d)
        y = _read(queries,local,remote[:full],None if logs is None else logs[:full])
        parts.append(y.reshape(full*BLOCK,b,h*d).transpose(0,1))
    if tail:
        local = kv[end-prior*BLOCK:].unsqueeze(0)
        y = _read(q[end:].unsqueeze(0),local,remote[-1:],None if logs is None else logs[-1:])
        parts.append(y.reshape(tail,b,h*d).transpose(0,1))
    return torch.cat(parts,dim=1)


def _modes(arm,layers):
    if arm not in ARMS:
        raise ValueError(arm)
    if layers is None:
        layers = (1,2,3,4)
    if type(layers) is int:
        layers = (layers,)
    layers = tuple(layers)
    if len(layers)==4 and all(type(i) is bool for i in layers):
        layers = tuple(i for i,x in enumerate(layers,1) if x)
    if any(type(i) is not int or not 1<=i<=4 for i in layers) or len(set(layers)) != len(layers):
        raise ValueError('expected distinct one-based layer numbers or a four-boolean mask')
    return tuple(arm if j in layers else 'Wide4' for j in range(1,5))


def _forward(layer,x,kind):
    if kind != 'dense':
        raise ValueError('expected a Dense reader')
    z = layer.qkv(layer.norm1(x))
    x = x + layer.out(attend(z,layer.offset_prior,layer.offset_arm))
    return x + layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))


def install(model,arm,layers=None):
    """Override all four layers on this instance. Unselected layers keep Wide4."""
    if model.kind != 'dense' or len(model.layers) != 4:
        raise ValueError('expected four Dense layers')
    for layer,w,mode in zip(model.layers,WIDE,_modes(arm,layers),strict=True):
        layer.offset_prior,layer.offset_arm = w,mode
        layer.forward = MethodType(crossed.Layer.forward if mode == 'Dense' else _forward,layer)
    return model


def cost(t,prior,arm,d=HEAD):
    """Logical counts for one layer, head and sequence. All byte estimates are FP32.

    Bias elements are shared across heads and batch rows. The peak packed KV
    estimate counts the largest single call. The scan estimate excludes library
    scratch, tensor metadata, allocator overhead, and any SDPA temporaries.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    first,full,tail = _geometry(t,prior)
    baseline = local_span.cost(t,prior)
    if arm == 'Dense':
        base,rect,calls = t*(t+1)//2,t*t,1
    else:
        base = baseline['causal_slots']
        rect,calls = baseline['rectangle_per_head'],baseline['calls']
    active = arm in MODES
    n = (full+int(tail>0)) if active else 0
    extra = (t-first)*SLOTS if active else 0
    weighted = arm.endswith('Log')
    means = arm in ('Mean','MeanLog')
    bias = peak = 0
    if n:
        main_width = SLOTS+first
        tail_width = SLOTS+prior*BLOCK+tail
        rect = first*first + full*BLOCK*main_width + tail*tail_width
        calls = 1+int(full>0)+int(tail>0)
        bias = (full if weighted else int(full>0))*BLOCK*main_width + tail*tail_width
        peak = max(full*main_width,tail_width if tail else 0)
    tiles = n*SLOTS if means else 0
    # Tile sums, prefix accumulation, subtraction and normalization of each group.
    adds = (tiles*(UNIT-1)+max(0,tiles-1)+tiles)*2*d
    return dict(causal_slots=base+extra,local_slots=base,extra_slots=extra,
                rectangle_per_head=rect,calls=calls,remote_blocks=n,
                remote_pairs=n*SLOTS,log_counts=n if weighted else 0,
                mean_source_rows=tiles*UNIT,prefix_tiles=tiles,
                prefix_endpoints=n*(SLOTS+1) if means else 0,
                prefix_table_bytes=(tiles+1)*2*d*4 if tiles else 0,
                mean_addsub=adds,mean_divisions=tiles*2*d,
                attention_macs=2*d*(base+extra),
                packed_kv_peak_bytes=peak*2*d*4,shared_bias_bytes=bias*4)


def slots(arm,t,layers=None):
    """F210 convention, logical vote count summed over the four layers per head."""
    return sum(cost(t,w,a)['causal_slots'] for w,a in zip(WIDE,_modes(arm,layers),strict=True))
