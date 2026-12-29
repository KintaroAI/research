"""Post hoc F149. Measure attention at every layer on the same rows as F146."""
import json
import math
from pathlib import Path
import sys

import torch

from check_story_depth import load_model
from crossed import BLOCK,HEAD,attend
from crossed_graph import write,digest


@torch.no_grad()
def examine(z,kind):
    batch,t,_=z.shape
    z=z.unflatten(-1,(-1,3,HEAD))
    q,k,v=z.transpose(1,2).unbind(3)
    kv=torch.cat((k,v),-1)
    saturated=[]
    entropy=[]
    expected=[]
    for i in range(0,t,BLOCK):
        end=i+BLOCK
        data=kv[:,:,:end]
        if kind=='tree':
            # Assemble successive ranges backwards from the last full
            # detail block. Real keys only, except empty slots and left pad.
            tail=max(0,i-BLOCK)
            banks=[]
            for j in range((t//BLOCK-1).bit_length()):
                start=max(0,tail-(BLOCK<<j))
                banks.append(kv[:,:,start:tail].mean(2,keepdim=True) if tail>start else
                             torch.zeros_like(kv[:,:,:1]))
                tail=start
            if i==0:
                banks.append(torch.zeros_like(kv[:,:,:BLOCK]))
            data=torch.cat([*banks,kv[:,:,max(0,i-BLOCK):end]],2)
        keys,values=data.chunk(2,-1)
        weights=(q[:,:,end-1:end]@keys.transpose(-2,-1)/math.sqrt(HEAD)).softmax(-1)
        saturated.append(weights.amax(-1)>.999)
        entropy.append(-torch.special.xlogy(weights,weights).sum(-1)/math.log(2))
        expected.append(weights@values)
    y=torch.cat(expected,2).transpose(1,2).flatten(2)
    actual=attend(z,kind)[:,BLOCK-1::BLOCK]
    error=float((y-actual).abs().max())
    torch.testing.assert_close(y,actual,rtol=1e-8,atol=1e-8)
    counts=torch.cat(saturated,2)
    return dict(n=counts.numel(),near_one=int(counts.sum()),by_head=counts.sum((0,2)).tolist(),
                bits=float(torch.cat(entropy,2).mean()),max_error=error,
                query_rms=float(q.square().mean().sqrt()),key_rms=float(k.square().mean().sqrt()))


def diagnostic(model,x):
    rows=[]
    def capture(layer,inputs,out):
        rows.append(examine(out,model.kind))
    hooks=[layer.qkv.register_forward_hook(capture) for layer in model.layers]
    try:
        with torch.no_grad():
            result=model.double()(x)
            assert torch.isfinite(result).all() and len(rows)==4
    finally:
        for h in hooks:
            h.remove()
    return rows


def check(out,cache):
    torch.set_num_threads(4)
    baseline=json.loads((out/'attention.json').read_text())
    inputs=torch.tensor(list((cache/'validation.bin').read_bytes()[:8*2048])).reshape(8,2048)
    evidence={}
    for key,old in baseline.items():
        if key.split('-')[0] not in ('Dense','Cross'):
            continue
        path=out/(key+'.pt')
        model=load_model(path,key.split('-')[0])
        rows=diagnostic(model,inputs)
        assert all(rows[0][k]==old[k] for k in ('n','near_one'))
        assert abs(rows[0]['bits']-old['bits'])<1e-8
        print(key,[r['near_one'] for r in rows],[round(r['bits'],2) for r in rows])
        evidence[key]=dict(sha=digest(path),layers=rows)
    write(out/'layers.json',evidence)


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
