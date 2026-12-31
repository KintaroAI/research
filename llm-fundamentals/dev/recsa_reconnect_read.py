"""F554. BF16 F435 DenseLong terminal, fresh causal prompt per block."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend

from recsa_reconnect_data import inputs,displaced,plan
from subword_common import fingerprint


@torch.no_grad()
def logits(model,x,manual=False):
    mode=SDPBackend.MATH if manual else SDPBackend.FLASH_ATTENTION
    with sdpa_kernel(mode),torch.autocast('cuda',dtype=torch.bfloat16):
        if not manual:
            return model(x[:,:-1],(slice(None),slice(-32,None)))
        h=model.table(x[:,:-1])
        rot=model.rot[:,:h.shape[1]]
        for layer in model.layers:
            z=layer.qkv(layer.in_norm(h))
            q,k,v=z.reshape(len(h),h.shape[1],3,4,64).permute(2,0,3,1,4)
            def apply(a):
                z=a.float()
                z=z*(z.square().mean(-1,keepdim=True)+1e-6).rsqrt()
                u,w=z.chunk(2,-1)
                c,s=rot
                return torch.cat((u*c-w*s,w*c+u*s),-1).bfloat16()
            q,k=apply(q),apply(k)
            with torch.autocast('cuda',enabled=False):
                cost=q.float()@k.float().transpose(-1,-2)/8
                cost.masked_fill_(torch.ones(h.size(1),h.size(1),device='cuda',dtype=torch.bool).triu(1),
                                  -torch.inf)
                ans=(cost.softmax(-1)@v.float()).bfloat16()
            h=h+layer.proj(ans.transpose(1,2).reshape_as(h))
            h=h+layer.ff(layer.ff_norm(h))
        return model.read(model.norm(h[:,-32:]))


@torch.no_grad()
def evaluate(model,x,r,name):
    assert len(x)%32==0
    r[name+'_sequence']=np.array(fingerprint(x))
    history=[]
    for t in torch.as_tensor(x,device='cuda',dtype=torch.long).split(32):
        z=logits(model,t)
        assert z.dtype==torch.bfloat16
        target=z.gather(2,t[:,-32:,None])[:,:,0].double()
        norm=z.double().logsumexp(2)
        history.append(torch.stack([target,norm],2))
    result=torch.cat(history).cpu().numpy().reshape(-1,128,2)
    assert np.isfinite(result).all()
    r[name+'_target']=result[:,:,0].astype('f2')
    r[name+'_norm']=result[:,:,1]
    r[name]=(result[:,:,1]-result[:,:,0])/np.log(2)


@torch.no_grad()
def pilot(model,panel):
    x=panel['Interrupted'][:128]
    positions=plan(np.zeros((128,4),'i8'),panel['source'][:128,1])
    src,tail=positions['Supplied']
    control=[(displaced(src[0]),128),tail]
    a,b=inputs(x,positions['Supplied']),inputs(x,control)
    r={}
    evaluate(model,a,r,'Known')
    evaluate(model,b,r,'Wrong')
    gain=(r['Wrong']-r['Known']).mean()
    print('Held-out pilot supplied versus displaced',gain,flush=True)
    assert gain>=.015
    t=torch.as_tensor(a[:32],device='cuda',dtype=torch.long)
    z=logits(model,t)
    alt=logits(model,t,True)
    err=(z.float()-alt.float()).abs()
    assert err.mean()<.03 and err.max()<.5
    ids=torch.arange(32,device=t.device)
    hidden=t.clone()
    hidden[:,-32:]=torch.where(ids[None]>=ids[:,None],(t[:,-32:]+19)%10000,t[:,-32:])
    after=logits(model,hidden)
    assert torch.equal(z[ids,ids],after[ids,ids])
    prob=z.double().softmax(-1)
    assert (prob.sum(2)-1).abs().max()<1e-10
    return dict(gain=float(gain),mean=float(err.mean()),largest=float(err.max()))
