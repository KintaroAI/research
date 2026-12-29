"""Post hoc first-layer attention check. Use actual prefixes in the first eight validation rows."""
import json
from pathlib import Path
import sys
import math

import torch
from crossed import Reader, sinusoid, attend, BLOCK, HEAD
from crossed_graph import write


@torch.no_grad()
def inspect(model, x, kind):
    layer=model.layers[0]
    b,t=x.shape
    qkv=layer.qkv(layer.norm1(model.embed(x)+sinusoid(model.width,'cpu')[:t]))
    qkv=qkv.unflatten(-1,(-1,3,HEAD))
    q,k,v=qkv.transpose(1,2).unbind(3)
    maxp,entropy,outputs=[],[],[]
    # Last query of each block, including the earliest block with empty slots.
    for end in range(BLOCK,t+1,BLOCK):
        if kind=='dense':
            keys,values=k[:,:,:end],v[:,:,:end]
        else:
            start=end-2*BLOCK
            keys,values=[],[]
            for bank,src in ((keys,k),(values,v)):
                size=BLOCK
                while size<t:
                    hi=max(0,end-BLOCK-size)
                    lo=max(0,hi-size)
                    bank.append(src[:,:,lo:hi].mean(2,True) if hi>lo and kind=='tree'
                                else torch.zeros_like(src[:,:,:1]))
                    size*=2
                if start<0:
                    bank.append(torch.zeros_like(src[:,:,:BLOCK]))
                bank.append(src[:,:,max(start,0):end])
            keys,values=torch.cat(keys,2),torch.cat(values,2)
        p=(q[:,:,end-1:end]@keys.transpose(-1,-2)/math.sqrt(HEAD)).softmax(-1)
        maxp.append(p.amax(-1))
        entropy.append(-torch.special.xlogy(p,p).sum(-1)/math.log(2))
        outputs.append(p@values)
    actual=attend(qkv,kind)[:,BLOCK-1::BLOCK]
    explicit=torch.cat(outputs,2).transpose(1,2).flatten(2)
    torch.testing.assert_close(actual,explicit,atol=1e-8,rtol=1e-8)
    peak=torch.cat(maxp,2)
    return dict(qkv_rms=float(layer.qkv.weight.square().mean().sqrt()),
                query_rms=float(q.square().mean().sqrt()),key_rms=float(k.square().mean().sqrt()),
                n=peak.numel(),near_one=int((peak>.999).sum()),
                bits=float(torch.cat(entropy,2).mean()),max_error=float((actual-explicit).abs().max()))


def check(out,cache):
    x=torch.tensor(list((cache/'validation.bin').read_bytes()[:8*2048])).reshape(8,2048)
    all_rows={}
    for path in sorted(out.glob('*-1???-*.pt')):
        arm,seed,tag=path.stem.split('-')
        if tag=='resume':
            continue
        m=Reader('Cross' if arm=='Exact' else arm).double()
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        r=inspect(m,x,'dense' if arm=='Exact' else m.kind)
        all_rows[path.stem]=r
        print(path.stem,r)
    write(out/'attention.json',all_rows)


if __name__=='__main__':
    check(Path(sys.argv[1]),Path(sys.argv[2]))
