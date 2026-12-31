"""F463. Score packets after parsing bytes read from fixed-stride files."""
import numpy as np
import torch

import envelope_wire as wire
import subword_chain as chain
from subword_common import digest
from subword_listener import gpu


def emit(out,label,kind,payload,n,verify):
    path = out/(label+'.bin')
    blob = wire.file(path,payload,verify)
    assert len(blob)==n*wire.STRIDE[kind]
    return blob,dict(size=len(blob),sha=digest(path),stride=wire.STRIDE[kind],kind=kind)


def numbers(ids):
    return gpu(np.ascontiguousarray(ids,dtype='i8'))


@torch.no_grad()
def fixed(lm,model,kind,data,y):
    code,ids = wire.parse(kind,data,len(y))
    if code is None:
        prefix = lm.table(numbers(ids))
    else:
        z = numbers(code) if kind in ('Rare','Tail') else gpu(code)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prefix = model.receive(lm,z,numbers(ids))
        assert prefix.shape==(len(y),16,256)
    chain.causal(lm,prefix[:256],y[:256,:8])
    return chain.query(lm,prefix,y)


@torch.no_grad()
def variable(lm,data,y,book):
    """Batch equal suffix lengths, then reassemble the original order."""
    suffix = wire.suffixes(data,len(y),book)
    sizes = np.fromiter(map(len,suffix),dtype='i4')
    out = {}
    cost = np.empty((len(y),16),dtype='f8')
    for n in np.unique(sizes):
        idx = np.flatnonzero(sizes==n)
        ids = numbers([suffix[i] for i in idx])
        rec,c = chain.query(lm,lm.table(ids),y[numbers(idx)])
        cost[idx] = c
        for k,v in rec.items():
            if k=='direct_sample':
                dst = idx[idx<2]
                if k not in out:
                    out[k] = np.empty((2,*v.shape[1:]),dtype=v.dtype)
                out[k][dst] = v[:len(dst)]
            else:
                if k not in out:
                    out[k] = np.empty((len(y),*v.shape[1:]),dtype=v.dtype)
                out[k][idx] = v
    return out,cost,suffix


def check_packet(kind,blob,history,field=None):
    parsed,ids = wire.parse(kind,blob,len(history))
    if kind=='RawSwap':
        expected = np.column_stack([np.roll(history[:,:48],len(history)//2,axis=0),history[:,48:]])
    elif kind=='RareLiteral':
        expected = np.column_stack([field,history[:,48:]])
    else:
        expected = history[:,-ids.shape[1]:]
    np.testing.assert_array_equal(ids,expected)
    if parsed is not None:
        np.testing.assert_array_equal(parsed,field)
    assert wire.emit(kind,history,field)==blob
