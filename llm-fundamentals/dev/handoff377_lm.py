"""F377. Frozen F258, ordinary causal scores of the complete continuations."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from subword_common import load,digest
from subword_model import Reader

PIN='01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'


def open_reader(root):
    f=root/'exp_00258/001_dense'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['decision']=='success'
    assert digest(f/'terminal.pt')==s['training']['weights']
    m=Reader()
    m.load_state_dict(torch.load(f/'terminal.pt',map_location='cpu',weights_only=True))
    return m.eval().requires_grad_(False)


def rows(d):
    q=d['ids'][d['q']].repeat(2,axis=0)
    r=d['ids'][d['r'].ravel()]
    prompt=np.broadcast_to(d['bridge'],(len(q),4))
    return torch.as_tensor(np.hstack([q,prompt,r]).astype('i8'))


def bits(logits,target):
    x=F.cross_entropy(logits.double().reshape(-1,10000),target.reshape(-1),reduction='none')
    return x.reshape_as(target)/math.log(2)


@torch.no_grad()
def prediction(m,d):
    out=[]
    for x in rows(d).split(32):
        assert x.shape[1]==20
        h=m.hidden(m.table(x[:,:-1]))
        out.append(bits(m.read(h[:,11:]),x[:,12:]))
    return torch.cat(out).numpy().reshape(-1,2,8)


@torch.no_grad()
def qualify(m,d):
    x=rows(d)[:4]
    logits=m.read(m.hidden(m.table(x[:,:-1]))[:,11:])
    cost=bits(logits,x[:,12:])
    # Recompute from separately truncated prefixes. The target ID is never visible.
    for i in range(8):
        y=m(x[:,:12+i],(slice(None),-1)).double()
        reference=(torch.logsumexp(y,1)-y[torch.arange(4),x[:,12+i]])/math.log(2)
        torch.testing.assert_close(cost[:,i],reference,atol=.0002,rtol=1e-5)
    expected=math.log2(10000)
    assert (bits(0*logits,x[:,12:])-expected).abs().max()<1e-10
