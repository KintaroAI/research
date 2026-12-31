"""F509. Mirror F506, with a replaceable source for older chronological groups."""
import numpy as np
import torch
import recsa_bands as base
from recsa_prefix import inputs,forecast

N = 16384
MODES = ('Local','Age','Donor')
WINDOWS = np.arange(1,113)*N+65536
DONORS = (np.arange(112)+56)%112


def mixture(q,k,v,h,other):
    # Raw keys and values of the donor never enter the receiving local band.
    width = 128*(h+1)
    local,index,clock,_,flat,mask = base.plan(N,q.device,h)
    key,value = base.band(k,local,width),base.band(v,local,width)
    if other is None:
        other = base.roll(k,index),base.roll(v,index)
    oldkeys,oldvalues = other
    keys = torch.cat((key,base.rotate(oldkeys,*clock)),-2)
    values = torch.cat((value,oldvalues),-2)
    s = (q.unflatten(2,(-1,128))@keys.transpose(-2,-1))*q.size(-1)**-.5
    s[...,:width] += mask
    s[...,width:] += flat.unsqueeze(-2)
    return (s.softmax(-1)@values).reshape_as(q),other


def forward(model,x,h,bank=None,check=False):
    rot = base.rotations(N,x.device)
    state = model.table(x)
    slots,states = [],[]
    for i,layer in enumerate(model.layers):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = base.qkv(layer,state)
        y,part = mixture(base.rotate(q,*rot),base.rotate(k,*rot),v.float(),
                         h,None if bank is None else bank[i])
        slots.append(part)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            state = base.update(layer,state,y.to(v.dtype))
        if check:
            states.append(state)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        result = model.read(model.norm(state)[:,-512:])
    return result,slots,states


def compare(x,original):
    x = x.reshape(28,4,-1)
    selected = x[:,3:,:] if original else x[:,:3,:]
    return selected


def cluster(x):
    z = x.reshape(2,14,-1).mean(axis=(0,2))
    draw = np.random.default_rng(5091).integers(14,size=(5000,14))
    return [float(z.mean()),*np.quantile(z[draw].mean(1),[.025,.975]).tolist()]


def grade(point,bound):
    return 'negative' if not point else 'success' if bound else 'inconclusive'


def decisions(local,donor):
    return dict(utility=grade(min(local[0],donor[0])>=.002,min(local[1],donor[1])>0),
                equivalent=grade(abs(donor[0])<.002,max(abs(donor[1]),abs(donor[2]))<.002))


def results(a):
    output = {}
    for h in ('1','4'):
        out = {}
        for key in ('New','Old'):
            def view(label):
                return compare(a[label],key=='Old')
            target = view('target')
            age,c = view('Age'+h+'bits'),view('Age'+h+'choice')
            table = {}
            for arm in MODES:
                b,chosen = view(arm+h+'bits'),view(arm+h+'choice')
                table[arm] = dict(bits=float(b.mean()),correct=int((chosen==target).sum()),
                                  changed=int((chosen!=c).sum()),saving=cluster(b-age),
                                  absolute=float(np.abs(b-age).mean()),harm=float((age-b).max()),
                                  best=float((b-age).max()))
            out[key] = dict(rows=table,decision=decisions(table['Local']['saving'],table['Donor']['saving']))
        output[h] = out
    return output
