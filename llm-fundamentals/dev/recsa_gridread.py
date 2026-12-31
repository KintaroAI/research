"""F552. Evaluate three openings and one Age4 forecast on the same history."""
import numpy as np
import torch
import recsa_bands as age
from recsa_contstory import N,COUNT,BANK,EQ
from recsa_contread import selected_attention
from recsa_contmeasure import forecast
from subword_common import fingerprint


@torch.no_grad()
def forecasts(model,x,centers):
    assert not torch.backends.cuda.matmul.allow_tf32
    assert x.size(1)==N and centers.shape==(len(x),3,COUNT)
    assert 0<=int(centers.min()) and int(centers.max())<BANK
    rot = age.rotations(N,x.device)
    state = model.table(x)
    m = 3*COUNT
    trial = torch.nn.functional.pad(state[:,-COUNT:].repeat(1,3,1),(0,0,0,N-m))
    for layer in model.layers:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q,k,v = age.qkv(layer,state)
            own = tuple(z[:,:,:m] for z in age.qkv(layer,trial))
        baseline = age.mixture(age.rotate(q,*rot),age.rotate(k,*rot),v.float(),'Age4')
        opened = selected_attention((k,v.float()),own,rot,centers)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            expanded = torch.nn.functional.pad(opened.to(v.dtype),(0,0,0,N-m))
            trial = age.update(layer,trial,expanded)
            state = age.update(layer,state,baseline.to(v.dtype))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model.read(model.norm(torch.cat((state[:,-COUNT:],trial[:,:m]),dim=1)))
    return z.view(len(x),4,COUNT,-1)


def pack(logits,targets,prior,earlier):
    """Store lossless BF16 output evidence and a digest per row. Age4 remains in F543."""
    assert logits.dtype==torch.bfloat16
    raw = logits.gather(-1,targets[:,None,:,None].expand(-1,4,-1,-1))[...,0]
    EQ(raw[:,0].float().cpu().numpy(),earlier['raw'][:,0])
    for k in ['normal','top','peak']:
        EQ(prior[k][:,0].cpu().numpy(),earlier[k][:,0])
    compact = dict(raw=raw[:,1:].contiguous().view(torch.uint16),
                   top=prior['top'][:,1:].to(torch.int16),
                   peak=prior['peak'][:,1:].bfloat16().contiguous().view(torch.uint16),
                   normal=prior['normal'][:,1:],scale=prior['scale'],
                   error=prior['error'].amax(-1),worst=prior['worst'].amax(-1))
    out = {k:v.cpu().numpy() for k,v in compact.items()}
    out['hash'] = np.array([fingerprint(item) for item in logits.view(torch.uint16).cpu().numpy()])
    return out


def decode(word):
    return (word.astype('<u4')<<16).view('<f4').astype(float)


def costs(z,earlier):
    raw = (z['normal']-decode(z['raw']))/np.log(2.)
    protected = np.minimum(raw-np.log2(z['scale']),earlier['loss'][:,:1]+.05)
    return np.concatenate([raw,protected],axis=1)
