"""F491. Evaluate each legal temporal bracketing through actual 14-byte Q4 records."""
import numpy as np
import torch

from bitmerge_io import messages,raw
from edgelevel_fit import quantize
from edgelevel_io import Panel
from envelope_wire import file
from subword_common import digest


def send(path,values,verify):
    assert values.ndim==2 and values.shape[1]==28 and values.dtype==torch.float16
    x = values.cpu().numpy()
    assert np.isfinite(x).all() and np.abs(x).max()<=1
    magnitude = np.minimum(np.floor(np.abs(x.astype('f4'))*8),7).astype('u1')
    fields = (x>=0).astype('u1')*8+magnitude
    data = file(path,(16*fields[:,::2]+fields[:,1::2]).tobytes(),verify)
    assert len(data)==14*len(values)
    packed = np.frombuffer(data,dtype='u1')
    v = np.column_stack((packed>>4,packed&15)).reshape(len(values),28)
    restored = np.where(v>=8,1.,-1.)*((v%8+.5)/8)
    y = torch.as_tensor(restored,device=values.device,dtype=torch.half)
    assert torch.equal(y,quantize(values))
    return y,dict(stride=14,size=len(data),sha=digest(path))


def intervene(x):
    assert x.shape[1:] in ((3,28),(158,))
    y = x.clone() if isinstance(x,torch.Tensor) else x.copy()
    if x.ndim==3:
        y[:,0] = x[:,0].roll(len(x)//2,0)
        assert torch.equal(y[:,1:],x[:,1:])
    else:
        y[:,:48] = np.roll(x[:,:48],len(x)//2,axis=0)
        np.testing.assert_array_equal(y[:,48:],x[:,48:])
    return y


def raw_swap(panel):
    x = panel.rows[:,48:206]
    moved = intervene(x)
    np.testing.assert_array_equal(intervene(moved),x)
    panel.record('RawBSwap',raw(panel.out,panel.name+'RawBSwap',moved,panel.lm,panel.target,
                               panel.verify,panel.files))


def trio(panel,label,layer):
    leaves = panel.edges[:,1:]
    donor = intervene(leaves)
    assert torch.equal(intervene(donor),leaves)

    def transmit(segment,pair):
        k = panel.name+label+segment
        u = messages(layer.values,pair).half()
        v,panel.files[k] = send(panel.out/(k+'.bin'),u,panel.verify)
        return v

    right = transmit('CD',leaves[:,1:])
    for suffix,v in (('',leaves),('Swap',donor)):
        left = transmit('BC'+suffix,v[:,:2])
        for side,pair in [('Left',(left,v[:,2])),('Right',(v[:,0],right))]:
            panel.root(label+side+suffix,layer,messages(layer.terminal,torch.stack(pair,1)))


@torch.no_grad()
def arm(panels,name,model):
    for panel in panels.values():
        side = Panel(panel.out,panel.name+name,panel.rows,panel.edges,panel.lm,panel.files,
                     panel.saved,panel.verify)
        side.evaluate(model)
        if model.label=='Tree':
            trio(side,'Tree',model)
        assert not set(name+k for k in side.cost)&set(panel.cost)
        panel.cost.update({name+k:v for k,v in side.cost.items()})
