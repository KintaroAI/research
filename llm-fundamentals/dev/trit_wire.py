"""F280. The same hard decisions drive the training root and its serialized fields."""
import numpy as np
import torch

SIZES = {'Trit':103,'Hybrid':96}


def codes(x,name):
    assert x.shape[1:]==(2,256)
    u = x.float()*16
    if name=='Trit':
        return (u>=-.60).float()+(u>=.60).float()
    assert name=='Hybrid'
    y = u[...,1::2]
    odd = (y>=-1).float()+(y>=0).float()+(y>=1).float()
    return torch.stack(((u[...,::2]>=0).float(),odd),-1).flatten(-2)


def reconstruct(code,name):
    c = code.float()
    if name=='Trit':
        z = c-1
    else:
        assert name=='Hybrid'
        z = torch.stack((4*c[...,::2]-2,2*c[...,1::2]-3),-1).flatten(-2)
    # Integer squared norm. A synthetic all-zero slot stays exactly zero.
    norm = z.square().sum(-1,keepdim=True).clamp_min(1).sqrt()
    return (z/norm).half().float()


def channel(x,name):
    y = reconstruct(codes(x.detach(),name),name)
    return y+(x-x.detach())


def pack_fields(c,name):
    assert c.shape[1:]==(2,256) and c.dtype==np.uint8
    if name=='Trit':
        assert c.max()<3
        padded = np.pad(c.reshape(len(c),512),((0,0),(0,3)))
        powers = np.array([1,3,9,27,81],dtype='u1')
        return padded.reshape(len(c),103,5) @ powers
    assert name=='Hybrid' and c[...,::2].max()<2 and c[...,1::2].max()<4
    fields = c[...,::2]+2*c[...,1::2]
    bits = (fields[...,None] >> np.arange(3,dtype='u1')) & 1
    return np.packbits(bits.reshape(len(c),768),axis=1,bitorder='little')


def fields(packet,name):
    assert packet.shape==(len(packet),SIZES[name]) and packet.dtype==np.uint8
    if name=='Trit':
        if packet.max()>=243 or packet[:,-1].max()>=9:
            raise ValueError('noncanonical ternary packet')
        powers = np.array([1,3,9,27,81],dtype='u1')
        c = (packet[...,None]//powers % 3).reshape(len(packet),515)[:,:512]
    else:
        bits = np.unpackbits(packet,axis=1,bitorder='little').reshape(len(packet),256,3)
        c = np.stack((bits[...,0],bits[...,1]+2*bits[...,2]),axis=-1)
    return c.reshape(len(packet),2,256)


def pack(x,name):
    if not torch.isfinite(x).all():
        raise ValueError('nonfinite root')
    return pack_fields(codes(x.detach(),name).byte().cpu().numpy(),name)


def unpack(packet,name,device):
    return reconstruct(torch.as_tensor(fields(packet,name),device=device),name)


def swap(packet,name,slot):
    # Byte 51 straddles the two slots in Trit. Swap components, never bytes.
    assert slot in (0,1) and len(packet)%2==0
    c = fields(packet,name)
    c[:,slot] = np.roll(c[:,slot],len(c)//2,axis=0)
    return pack_fields(c,name)
