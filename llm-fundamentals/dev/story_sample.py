"""F146. Paired CPU completions checked against every full-context logit."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from crossed import Reader, HEAD, BLOCK, intervals, regroup, sinusoid
from crossed_graph import write, digest

PROMPTS = (
    'Once upon a time, a little',
    'Mia lost her red ball. She looked under the',
    'Tom had two apples. He gave one to his sister. Now',
    'The little blue bird could not fly because',
    '"Please do not open the box," Mom said.',
    'It was raining, so Ben and Lily',
    'The dog was afraid of the dark. One night',
    'Sam wanted to help his friend, but',
)
T,N,TEMP=2048,720,.8


class Stream:
    """Growing K/V for Dense, two blocks and prefix sums for Cross."""
    def __init__(self,m,b):
        assert m.arm in ('Dense','Cross')
        self.m,self.t=m,0
        self.hi,self.lo,self.length=intervals(T//BLOCK,'cpu')
        self.r=self.hi.size(1)
        n=T if m.arm=='Dense' else 2*BLOCK+self.r
        tail = (m.width//HEAD,2,HEAD)
        self.detail=m.embed.weight.new_zeros(len(m.layers),b,n,*tail)
        self.prefix=m.embed.weight.new_zeros(len(m.layers),b,T//BLOCK+1,*tail)
        self.pos=sinusoid(m.width,'cpu')

    def step(self,byte):
        m=self.m
        j,k=divmod(self.t,BLOCK)
        x=m.embed(byte)+self.pos[self.t]
        for i,layer in enumerate(m.layers):
            if i:
                x=regroup(x,m.order if i%2 else m.inv)
            a,p=self.detail[i],self.prefix[i]
            if m.arm=='Dense':
                idx=self.t
            else:
                idx=self.r+BLOCK+k
                if not k:
                    a[:,self.r:self.r+BLOCK]=a[:,-BLOCK:]
                    a[:,:self.r]=(p[:,self.hi[j]]-p[:,self.lo[j]])/self.length[j,:,None,None,None]
            qkv=layer.qkv(layer.norm1(x)).reshape(len(x),-1,3,HEAD)
            a[:,idx]=qkv[:,:,1:]
            if m.arm=='Cross' and k==BLOCK-1:
                p[:,j+1]=p[:,j]+a[:,-BLOCK:].mean(1)
            key,value=a[:,:idx+1].transpose(1,2).unbind(3)
            y=F.scaled_dot_product_attention(qkv[:,:,:1],key,value)
            x=x+layer.out(y.flatten(1))
            x=x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))
        self.t+=1
        return F.linear(m.norm(regroup(x,m.inv)),m.embed.weight)


@torch.inference_mode()
def generate(m):
    prompts=[p.encode() for p in PROMPTS]
    raw=list(map(bytearray,prompts))
    noise=[torch.rand(N,generator=torch.Generator().manual_seed(14600+i),dtype=torch.float64)
           for i in range(len(prompts))]
    stream=Stream(m,len(prompts))
    logits=[]
    for t in range(N+max(map(len,prompts))-1):
        z=stream.step(torch.tensor([s[t] if t<len(s) else 0 for s in raw]))
        logits.append(z)
        cdf=(z/TEMP).softmax(-1).cumsum(-1)
        for i,s in enumerate(raw):
            n=len(s)-len(prompts[i])
            if t+1==len(s) and n<N and not s.endswith(b'\n\n'):
                s.append(min(255,int(torch.searchsorted(cdf[i],noise[i][n]))))
        if all(len(s)-len(p)==N or s.endswith(b'\n\n') for p,s in zip(prompts,raw)):
            break
    serial=torch.stack(logits,1)
    results=[]
    for i,(p,s) in enumerate(zip(prompts,raw)):
        assert len(s)<=T and (len(s)==len(p)+N or s.endswith(b'\n\n'))
        x=torch.zeros(1,T,dtype=torch.long)
        x[0,:len(s)]=torch.tensor(list(s))
        parallel=m(x)[0,:len(s)-1]
        err=(parallel-serial[i,:len(s)-1]).abs().max().item()
        assert err<1e-8,err
        cdf=(parallel[len(p)-1:]/TEMP).softmax(-1).cumsum(-1)
        release=(cdf<noise[i][:len(cdf),None]).sum(-1).clamp_max(255)
        assert torch.equal(release,x[0,len(p):len(s)])
        extra=s[len(p):]
        results.append(dict(prompt=p.decode(),seed=14600+i,continuation=extra.decode(errors='replace'),
                            hex=extra.hex(),n=len(extra),stopped=s.endswith(b'\n\n'),max_error=err))
    return results


def main(out):
    result=dict(temperature=TEMP,max_bytes=N,fits={})
    torch.set_num_threads(2)
    for arm in ('Dense','Cross'):
        for seed in (1461,1462):
            name=f'{arm}-{seed}'
            path=out/f'{name}-final.pt'
            m=Reader(arm).eval()
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            rows=generate(m.double())
            result['fits'][name]=dict(sha=digest(path),rows=rows)
            print(name,'ended',sum(r['stopped'] for r in rows),'max error',max(r['max_error'] for r in rows))
    write(out/'samples.json',result)


if __name__=='__main__':
    main(Path(sys.argv[1]))
