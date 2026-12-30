"""F397. Paired changes of a frozen leaf's scale, with slot-wise diagnostics."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

HEADS = ('Unchanged','Blend','Text','Wrong','Latent')
ALL = (*HEADS,'Amplified')
FACTOR = 19.3


def normalize(x):
    return F.normalize(x.float(),dim=-1).half().float()


def amplified(x):
    return (x.float()*FACTOR).half().float()


def measures(x,y):
    a,b = x.double(),y.double()
    return torch.stack([a.square().sum(-1),b.square().sum(-1),(a*b).sum(-1)],-1)


def stats(terms):
    a,b,dot = np.moveaxis(terms,-1,0)
    assert np.isfinite(terms).all() and min(a.min(),b.min())>0
    x,y = np.sqrt(a),np.sqrt(b)
    cosine = dot/(x*y)
    delta = float(abs(1-y).max())
    assert delta<.001 and cosine.mean()>.99999
    return dict(raw=float(x.mean()),mean=float(y.mean()),deviation=delta,cosine=float(cosine.mean()))


@torch.no_grad()
def reads(tree,models,features):
    assert len(features)%256==0
    predictions = {}
    proof = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for tag in ALL:
            original,changed,checks = [],[],[]
            for x in features.split(256):
                if tag in ('Unchanged','Amplified'):
                    h = x[:,2].float().contiguous().view(-1,2,256)
                    if tag=='Amplified':
                        h = amplified(h)
                else:
                    h = models[tag](x.float())
                unit = normalize(h)
                checks.append(measures(h,unit))
                original.append(tree.read(h).argmax(-1))
                changed.append(tree.read(unit).argmax(-1))
            for suffix,items in [('',original),('Unit',changed)]:
                predictions[tag+suffix] = torch.cat(items).cpu().numpy().reshape(-1,8,8).astype('<u2')
            proof[tag] = torch.cat(checks).cpu().numpy().reshape(-1,8,2,3)
    return predictions,proof


def compare(rates):
    up = rates['LatentUnit']
    delta = dict(Half=up-.5*(rates['Unchanged']+rates['Latent']),
                 BlendText=rates['BlendUnit']-rates['TextUnit'])
    for k in ALL:
        delta[k] = rates[k+'Unit']-rates[k]
    matrix = np.concatenate(list(delta.values()),axis=1)
    rng = np.random.default_rng(3971)
    n = len(matrix)
    boot = np.concatenate([matrix[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    bands = np.stack([matrix.mean(0),*np.quantile(boot,[.025,.975],axis=0)],axis=1)
    labels = [k+'_'+m for k in delta for m in ('joint','ids')]
    pairs = dict(zip(labels,bands.tolist(),strict=True))
    checks = {m:pairs['Half_'+m][1]>0 for m in ('joint','ids')}
    return dict(paired=pairs,checks=checks,decision='success' if all(checks.values()) else 'negative')
