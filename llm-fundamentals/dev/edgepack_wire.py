"""F484. Fixed-width big-endian sign and uniform magnitude on each coordinate."""
import numpy as np
import torch

from envelope_wire import file
from subword_common import digest

BITS = (1,2,3,4,6,8)


def pack(x,bits):
    assert bits in BITS and x.shape[1:]==(2,28) and x.dtype==np.float16
    assert np.isfinite(x).all() and (np.abs(x)<=1).all()
    m = 1<<(bits-1)
    magnitude = np.minimum(m-1,(np.abs(x.astype('f4'))*m).astype('u1'))
    levels = ((x>=0)*m+magnitude).reshape(len(x),56)
    payload = (levels[:,:,None]>>np.arange(bits-1,-1,-1))&1
    return np.packbits(payload.reshape(len(x),-1),axis=1).tobytes()


def decode(payload,n,bits,unit=False):
    assert bits in BITS and n>0 and len(payload)==n*7*bits
    assert not unit or bits==1
    rows = np.unpackbits(np.frombuffer(payload,'u1')).reshape(n,2,28,bits)
    signs = 2*rows[:,:,:,0].astype('f4')-1.
    if unit:
        return signs.astype('f2')
    scale = 1<<(bits-1)
    magnitude = rows[:,:,:,1:] @ (1<<np.arange(bits-2,-1,-1))
    return (signs*((magnitude+.5)/scale)).astype('f2')


def edge(out,label,x,tag,verify,files):
    assert x.dtype==torch.float16
    bits = 1 if tag=='Signs' else int(tag[1:])
    values = x.cpu().numpy()
    path = out/(label+'.bin')
    payload = file(path,pack(values,bits),verify)
    y = decode(payload,len(x),bits,tag=='Signs')
    assert np.array_equal(y>=0,values>=0) and pack(y,bits)==payload
    if tag=='Signs':
        assert np.abs(y).min()==np.abs(y).max()==1
    else:
        assert np.max(np.abs(y.astype('f4')-values.astype('f4')))<=2.**(-bits)
    files[label] = dict(size=len(payload),stride=7*bits,sha=digest(path),bits=bits)
    return torch.as_tensor(y,device=x.device)
