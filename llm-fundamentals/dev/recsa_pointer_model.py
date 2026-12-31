"""F544. Expose only past memory IDs, their retrieval scores and the current reader state."""
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from subword_common import digest

STEPS=(0,512,2048,4096,8192)
LN2=np.log(2.)


class Head(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(259,64),nn.GELU(),nn.Linear(64,1))
        nn.init.zeros_(self.gate[2].weight)
        nn.init.constant_(self.gate[2].bias,-5.)
        self.attention=attention
        if attention:
            self.q=nn.Linear(256,64)
            self.k=nn.Linear(512,64,bias=False)
            self.bonus=nn.Parameter(torch.zeros(2))

    def forward(self, emb, h, entropy, last, words, cos):
        b,s,_=h.shape
        side=cos.sort(-1).values[:,None].expand(-1,s,-1)
        gate=self.gate(torch.cat((h,entropy[...,None],side),-1)).squeeze(2)
        if not self.attention:
            return gate,gate.new_full((b,s,256),1/256)
        prev=F.pad(words[:,:,:-1],(1,0),value=-1)
        # The last row of the table is a padding vector for missing predecessors.
        keys=self.k(torch.cat((emb[words],emb[prev]),-1)).view(b,256,64)
        same=last[:,:,None]==prev.reshape(b,1,256)
        sim=cos[:,:,None].expand(-1,-1,128).reshape(b,1,256)
        score=self.q(h)@keys.transpose(1,2)/8+self.bonus[0]*sim+self.bonus[1]*same
        return gate,score.softmax(2)


def fresh(arm):
    torch.manual_seed(5441)
    return Head(arm=='Pointer').cuda()


def table(lm):
    return F.pad(F.normalize(lm.table.weight[:10000],dim=1),(0,0,0,1))


def batch(data,dev='cuda'):
    return {k:torch.as_tensor(v,device=dev,dtype=torch.float32 if k in ('cos','broken')
                               else torch.long) for k,v in data.items()}


@torch.no_grad()
def read(lm,tokens):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        h=lm.hidden(lm.table(tokens[:,:-1]))[:,-32:]
        z=lm.read(h)
    logp=z.double().log_softmax(-1)
    row=logp.gather(2,tokens[:,-32:,None]).squeeze(2)
    return h.float().contiguous(),-(logp.exp()*logp).sum(-1).float(),row,z


def cache(lm,data):
    h,ent,p=zip(*(read(lm,x)[:3] for x in data['text'].split(32)))
    data.update(h=torch.cat(h),ent=torch.cat(ent),p=torch.cat(p))


def cost(net,data,emb,idx):
    r=data['index'][idx]
    words=data['records'][idx]
    x=data['text'][r]
    g,m=net(emb,data['h'][r],data['ent'][r],x[:,95:-1],words,data['cos'][idx])
    match=words.flatten(1)[:,None]==x[:,-32:,None]
    p=(m*match).sum(-1)
    logp=torch.where(p>0,p.clamp_min(1e-35).log(),-torch.inf)
    return -torch.logaddexp(F.logsigmoid(-g)+data['p'][r],F.logsigmoid(g)+logp)/LN2


@torch.no_grad()
def validate(net,data,emb):
    ids=torch.arange(len(data['index']),device=emb.device)
    return torch.cat([cost(net,data,emb,row) for row in ids.split(128)]).cpu().numpy()


def schedule(j):
    if j<=256:
        return .001*j/256
    return .00055+.00045*np.cos(np.pi*(j-256)/7936)


def step(net,opt,data,emb,idx,j):
    opt.param_groups[0]['lr']=float(schedule(j))
    opt.zero_grad(set_to_none=True)
    bits=cost(net,data,emb,idx).mean()
    bits.backward()
    norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return torch.stack((bits.detach(),norm))


def fit(arm,out,parts,emb,log,verify):
    net=fresh(arm)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,fused=True)
    order=torch.as_tensor(log['order'],device='cuda',dtype=torch.long)
    base=float(-parts['Val']['p'].mean()/LN2)
    scores,trace,hashes=[],[],{}
    start=perf_counter()
    for j in range(8193):
        if j and not verify:
            trace.append(step(net,opt,parts['Train'],emb,order[j-1],j))
        if j in STEPS:
            file=out/f'{arm}-{j}.pt'
            if verify:
                net.load_state_dict(torch.load(file,weights_only=True,map_location='cpu'))
            else:
                assert not file.exists()
                torch.save(net.state_dict(),file)
            hashes[str(j)]=digest(file)
            scores.append(validate(net,parts['Val'],emb))
            value=scores[-1].mean()
            assert np.isfinite(value) and (j not in STEPS[1:-1] or value<=base+.05)
            print(arm,j,'held-out savings',round(base-value,7),'elapsed',round(perf_counter()-start,2),flush=True)
    log[arm+'_validation']=np.stack(scores)
    means=np.mean(scores,axis=(1,2))
    best=STEPS[1+int(means[1:].argmin())]
    net.load_state_dict(torch.load(out/f'{arm}-{best}.pt',weights_only=True,map_location='cpu'))
    path=out/f'{arm}.npy'
    if not verify:
        np.save(path,torch.stack(trace).cpu().numpy())
    a=np.load(path)
    assert a.shape==(8192,2) and np.isfinite(a).all()
    return net.eval(),dict(best=best,validation=means.tolist(),base=base,weights=hashes,
                           trace=digest(path),parameters=sum(x.numel() for x in net.parameters()))
