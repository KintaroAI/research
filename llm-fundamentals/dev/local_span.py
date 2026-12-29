"""F210. Exact block-local causal attention, without left padding.

The input is already projected and, for F157, already normalized. Use
span in place of crossed.attend, or install on an existing Dense reader.
"""
from types import MethodType

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

BLOCK, HEAD = 128, 64


def _validate(prior):
    if type(prior) is not int or prior < 0:
        raise ValueError('prior must be a nonnegative number of complete blocks')


def _read(q, k, v):
    # For rectangular CUDA Flash attention, the last query lines up with
    # the last key. For a square prefix PyTorch uses ordinary causal SDPA.
    return F.scaled_dot_product_attention(q,k,v,
        attn_mask=causal_lower_right(q.size(2),k.size(2)))


def span(qkv, prior):
    """[batch,T,heads,3,d] or [batch,T,heads*3*64] -> [batch,T,heads*d].

    Query i sees exactly max(0, (i//128 - prior)*128) through i. For
    complete long inputs two SDPA calls handle prefix and all other blocks.
    An unfinished last block gets one more rectangular call. Inputs remain
    independent across rows. No full-sequence mask, synthetic keys or RNG.
    """
    _validate(prior)
    if qkv.ndim == 3:
        if not qkv.size(2) or qkv.size(2)%(3*HEAD):
            raise ValueError('expected a multiple of 192 projected channels')
        qkv = qkv.unflatten(-1,(-1,3,HEAD))
    if qkv.ndim != 5 or qkv.size(3) != 3 or min(qkv.shape) < 1:
        raise ValueError('expected [batch,T,heads,3,d] with positive dimensions')
    b,t,h,_,d = qkv.shape
    width = (prior+1)*BLOCK
    if t <= width:
        q,k,v = qkv.transpose(1,2).unbind(3)
        return _read(q,k,v).transpose(1,2).reshape(b,t,h*d)

    # Collapse rows into independent heads instead of repeating each row's
    # K/V data for every block. One O(T) transpose copy when B and H exceed
    # one. Unfold yields overlapping read-only views with last stride 1.
    q,k,v = qkv.transpose(0,1).reshape(t,b*h,3,d).unbind(2)
    start = prior*BLOCK
    full = t//BLOCK*BLOCK
    chunks = []

    def append(q, k, v):
        y = _read(q,k,v)
        chunks.append(y.transpose(1,2).reshape(-1,b,h*d).transpose(0,1))

    def single(lo, first, end):
        append(q[first:end].transpose(0,1).unsqueeze(0),
               k[lo:end].transpose(0,1).unsqueeze(0),
               v[lo:end].transpose(0,1).unsqueeze(0))

    if start:
        single(0,0,start)
    # Window j starts at 128*j, and its queries begin at 128*(j+prior).
    # Unfold's backward sums contributions into every shared original K/V.
    append(q[start:full].reshape(-1,BLOCK,b*h,d).transpose(1,2),
           k[:full].unfold(0,width,BLOCK).transpose(-1,-2),
           v[:full].unfold(0,width,BLOCK).transpose(-1,-2))
    if full < t:
        single(full-start,full,t)
    return torch.cat(chunks,dim=1) if len(chunks) > 1 else chunks[0]


def _forward(layer, x, kind):
    if kind != 'dense':
        raise ValueError('expected a Dense reader')
    z = layer.qkv(layer.norm1(x))
    x = x+layer.out(span(z,layer.span_prior))
    return x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))


def install(model,prior):
    """Bind to this Dense reader, retaining projection hooks and state keys.

    Install on each newly constructed reader. Incremental decoders which
    implement their own attention do not use this replacement.
    """
    _validate(prior)
    if model.kind != 'dense':
        raise ValueError('expected a Dense reader')
    model.span_prior = prior
    for layer in model.layers:
        layer.span_prior = prior
        layer.forward = MethodType(_forward,layer)
    return model


def cost(t,prior):
    """Logical row counts for one sequence, layer and head, excluding backward."""
    _validate(prior)
    if type(t) is not int or t <= 0:
        raise ValueError('positive integer length required')
    m,tail = divmod(t,BLOCK)
    w = min(m,prior)
    # Sum min(i,prior) for i in range(m). The final short block is separate.
    previous = w*(w-1)//2 + (m-w)*w
    slots = (previous*BLOCK**2 + m*BLOCK*(BLOCK+1)//2 +
             tail*w*BLOCK + tail*(tail+1)//2)
    width = (prior+1)*BLOCK
    if t <= width:
        rectangle,kv,calls = t*t,t,1
    else:
        p = prior*BLOCK
        rectangle = p*p + (m-prior)*BLOCK*width
        kv = p+(m-prior)*width
        calls = 1+int(prior>0)+int(tail>0)
        if tail:
            rectangle += tail*(p+tail)
            kv += p+tail
    return dict(causal_slots=slots,rectangle_per_head=rectangle,kv_rows=kv,calls=calls)
