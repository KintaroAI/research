"""F477. Persist and read actual child messages before computing the hard root."""
import numpy as np
import torch

import bitmerge_io as io
import envelope_wire as wire
from subword_common import digest


def pack(x,soft):
    assert x.ndim==3 and x.shape[1:]==(2,x.shape[2]) and x.shape[2] in (28,112)
    if soft:
        assert x.dtype==np.float16 and np.isfinite(x).all() and (np.abs(x)<=1).all()
        return x.astype('>f2').tobytes()
    assert (np.abs(x)==1).all()
    return np.packbits((x>0).reshape(len(x),-1),axis=1).tobytes()


def decode(payload,n,width,soft):
    assert n>0 and width in (28,112) and len(payload)==n*((4*width) if soft else width//4)
    if soft:
        values = np.frombuffer(payload,dtype='>f2').astype('f2')
        assert np.isfinite(values).all() and (np.abs(values)<=1).all()
    else:
        values = 2*np.unpackbits(np.frombuffer(payload,dtype='u1')).astype('f4')-1
    return values.reshape(n,2,width)


def edge(out,name,layer,signals,verify,files):
    key = name+'Children'
    path = out/(key+'.bin')
    x = signals.cpu().numpy()
    assert x.shape[1:]==(2,layer.width)
    payload = wire.file(path,pack(x,layer.soft),verify)
    decoded = decode(payload,len(x),layer.width,layer.soft)
    np.testing.assert_array_equal(decoded,x,strict=True)
    assert pack(decoded,layer.soft)==payload
    files[key] = dict(sha=digest(path),size=len(payload),stride=len(payload)//len(x),
                      saturation=float((np.abs(decoded.astype('f4'))>=.99).mean()))
    return torch.as_tensor(decoded,device=signals.device)


@torch.no_grad()
def inputs(out,key,layer,bank,verify,files):
    assert bank.shape[1:]==(2,6,256)
    if layer.design=='Direct':
        yield '',io.messages(layer.emit,bank)
        yield 'Swap',io.messages(layer.emit,io.swap(bank,'Swap'))
    else:
        pair = edge(out,key,layer,io.messages(layer.leaf_codes,bank),verify,files)
        yield '',io.messages(layer.merge,pair)
        yield 'Swap',io.messages(layer.merge,io.swap(pair,'Swap'))
        if layer.soft:
            signs = torch.where(pair>=0,1.,-1.)
            yield 'Signs',io.messages(layer.merge,signs)


@torch.no_grad()
def evaluate(out,label,model,lm,cases,banks,prices,files,saved,verify):
    from envelope_io import numbers
    from subword_countwords import store
    for panel,rows in cases.items():
        truth = numbers(rows[:,206:])
        for tag,code in inputs(out,panel+label,model,banks[panel][:,2:],verify,files):
            key = label+tag
            rec,prices[panel][key] = io.root(
                out,panel+key,model.message,lm,rows[:,144:206],truth,code,verify,files)
            saved[panel+key] = store(out,panel+key,rec,verify)[0]
            if tag:
                files[panel+key]['changes'] = float((code!=reference).sum(1).float().mean())
            else:
                reference = code
        if model.kind=='Latest':
            np.testing.assert_array_equal(prices[panel][label],prices[panel][label+'Swap'])
