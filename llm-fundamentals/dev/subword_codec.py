"""Two independent message slots per span. The decoder receives only the payload."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from subword_model import Reader, FIRST, WORDS, WIDTH

ARMS = ('Mean','Vector','Hard')
BATCH = 256


def unit(x):
    return F.normalize(x.float(),dim=-1)


def pack(ids):
    """Pack integer pairs into three little-endian bytes, first symbol low."""
    assert ids.ndim==2 and ids.shape[1]==2 and ids.min()>=0 and ids.max()<4096
    i = ids.astype('<u4')
    x = i[:,0]+4096*i[:,1]
    return ((x[:,None] >> np.array([0,8,16],dtype='<u4')) & 255).astype('u1')


def unpack(wire):
    assert wire.shape[1]==3 and wire.dtype==np.uint8
    x = wire.astype('<u4') @ np.array([1,256,65536],dtype='<u4')
    return np.stack((x%4096,x//4096),-1).astype('i8')


def payload(values):
    if values.ndim==2:
        return pack(values)
    return np.ascontiguousarray(values,dtype='<f2').view('u1').reshape(len(values),-1)


def restore(raw,device):
    if raw.shape[1]==3:
        return torch.as_tensor(unpack(raw),device=device)
    assert raw.shape[1]==4*WIDTH and raw.dtype==np.uint8
    x = np.ascontiguousarray(raw).view('<f2').reshape(-1,2,WIDTH)
    return torch.as_tensor(x.astype('f4'),device=device)


class Codec(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.base = Reader()
        self.positions = nn.Parameter(torch.randn(8,WIDTH)*.02)

    def requests(self,ids):
        w = self.base.table.weight
        r = w[WORDS:FIRST].expand(len(ids),-1,-1)
        h = self.base.hidden(torch.cat([self.base.table(ids),r],dim=1))
        if self.arm=='Mean':
            return unit(h[:,:8].reshape(len(ids),2,4,WIDTH).mean(dim=2))
        return unit(h[:,8:])

    def dictionary(self):
        return unit(self.base.table.weight[FIRST:])

    def quantize(self,h):
        with torch.autocast(h.device.type,enabled=False):
            table = self.dictionary()
            ids = (h.float() @ table.T).argmax(-1)
            selected = F.embedding(ids,table)
            update = (selected-h.detach()).square().sum(-1).mean()
            commit = (h-selected.detach()).square().sum(-1).mean()
            return ids, selected.detach()+(h-h.detach()), update+.25*commit

    def channel(self,h):
        if self.arm=='Hard':
            return self.quantize(h)
        v = h.half().float()
        return v, v, v.new_zeros(())

    def encode(self,ids):
        return self.channel(self.requests(ids))[0]

    def values(self,message):
        if self.arm=='Hard':
            return F.embedding(message,self.dictionary())
        return message

    def read(self,values):
        prompts = self.positions.expand(len(values),-1,-1)
        x = torch.cat((.32*values,prompts),dim=1)
        return self.base.read(self.base.hidden(x)[:,2:])

    def decode(self,message):
        return self.read(self.values(message))

    def forward(self,ids):
        _,q,aux = self.channel(self.requests(ids))
        return self.read(q), aux


def objective(model,batch):
    logits,aux = model(batch)
    ce = F.cross_entropy(logits.float().flatten(0,1), batch.flatten())
    return ce+aux, ce, aux
