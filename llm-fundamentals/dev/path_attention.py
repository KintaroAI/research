"""F236. A final-layer query can follow selected means to their original keys."""
from functools import lru_cache
import math

import numpy as np
import torch
from torch.nn import functional as F

import forest_attention as tree

B = 128
POLICIES = ('Base','Key4','Key16','Key32','Shift','Near','Given','Full')


@lru_cache(maxsize=1024)
def ranges(q):
    """Return the sorted addresses and exponents of the entire disjoint cover."""
    remote = max(0,q//B-4)
    starts,levels = [],[]
    for l,i in tree.cover(remote,'Recent'):
        starts.append(np.arange(i*B,(i+1)*B,dtype=np.int32)<<l)
        levels.append(np.full(B,l,dtype=np.int32))
    local = np.arange(remote*B,q+1,dtype=np.int32)
    starts.append(local)
    levels.append(np.zeros_like(local))
    return np.concatenate(starts),np.concatenate(levels)


def provided(q,first,length):
    """Control with privileged access. All keys outside the exposed path still vote."""
    a,l = ranges(q)
    hits = ((a<first+length)&(a+(1<<l)>first)&(l>0))
    pending = [(int(x),int(y)) for x,y in zip(a[hits],l[hits])]
    tail = []
    while pending:
        x,y = pending.pop()
        if y and x<first+length and x+(1<<y)>first:
            pending.extend(((x,y-1),(x+(1<<(y-1)),y-1)))
        else:
            tail.append((x,y))
    if not tail:
        return a,l
    p,v = np.array(tail).T
    return np.r_[a[~hits],p],np.r_[l[~hits],v]


def pad(parts,device):
    count = max(len(a) for a,_ in parts)
    indices = np.zeros((2,len(parts),count),np.int32)
    indices[1].fill(-1)
    for j,(a,l) in enumerate(parts):
        indices[0,j,:len(a)] = a
        indices[1,j,:len(l)] = l
    return torch.tensor(indices,device=device).unbind()


class Archive:
    """Each row represents one head at one requested query. Keys are normalized."""
    def __init__(self,z,batch,positions):
        b,t,h,_,d = z.shape
        assert t%B==0 and (t&(t-1))==0 and h*d==256
        self.h,self.t = h,t
        self.max_level = (t//B).bit_length()-1
        dev = z.device
        self.positions = np.asarray(positions)
        bi,pi = (torch.tensor(v,device=dev,dtype=torch.long) for v in (batch,self.positions))
        self.ids = (bi[:,None]*h+torch.arange(h,device=dev)).reshape(-1,1)
        self.q = z[bi,pi,:,0].reshape(-1,1,d)/math.sqrt(d)
        # Index (level, start>>level) is stable within a layer and prompt.
        layers = tuple(tree.levels(z[:,:,:,1:].transpose(0,1).reshape(t//B,B,b*h,2,d)))
        self.offsets = torch.tensor([0]+list(np.cumsum([len(a)*B for a in layers[:-1]])),
                                    device=dev,dtype=torch.long)
        self.kv = torch.cat(layers).view(-1,b*h,2,d).transpose(0,1)
        self.a,self.l = self.repeat(pad([ranges(int(i)) for i in positions],dev))
        self.z = self.dots(self.a,self.l)

    def repeat(self,x):
        return tuple(v.repeat_interleave(self.h,dim=0) for v in x)

    def vectors(self,a,l,component):
        safe = l.clamp_min(0)
        index = self.offsets[safe]+(a>>safe)
        return self.kv[self.ids,index,component]

    def dots(self,a,l):
        k = self.vectors(a,l,0)
        return (k*self.q).sum(-1).masked_fill(l<0,-torch.inf)

    def full(self):
        # Full is explicit and quadratic if requested at every query.
        p = torch.as_tensor(self.positions,device=self.q.device).repeat_interleave(self.h)
        a = torch.arange(int(self.positions.max())+1,device=p.device,dtype=torch.int32)
        a = a[None].expand(len(p),-1)
        l = -(a>p[:,None]).int()
        return a,l,self.dots(a,l)

    def descend(self,policy):
        k = int(policy[3:]) if policy.startswith('Key') else 32
        rank = self.a.float() if policy=='Near' else self.z
        # topk uses the same ordered list for the main and displaced controls.
        choice = torch.topk(rank.masked_fill(self.l<=0,-torch.inf),k,dim=1).indices
        if policy=='Shift':
            choice = choice ^ (B//2)
        a,l,z = [v.gather(1,choice) for v in (self.a,self.l,self.z)]
        ok = l>0
        # If there is no compressed node the original partition is retained.
        base = self.l.scatter(1,choice,torch.where(ok,-1,l))
        starts,levels,scores = [self.a],[base],[self.z]
        for _ in range(self.max_level):
            current = l>0
            half = (l-1).clamp_min(0)
            nxt = torch.where(current,half,-1)
            right = torch.where(current,a+(1<<half),a)
            left_score,right_score = self.dots(torch.cat([a,right],1),
                                                torch.cat([nxt,nxt],1)).chunk(2,dim=1)
            go = current if policy=='Near' else right_score>left_score
            starts.append(torch.where(go,a,right))
            levels.append(nxt)
            scores.append(torch.where(go,left_score,right_score))
            a = torch.where(go,right,a)
            z = torch.where(current,torch.where(go,right_score,left_score),z)
            l = torch.where(current,nxt,l)
        starts.append(a)
        levels.append(torch.where(ok,l,-1))
        scores.append(z)
        return tuple(torch.cat(v,1) for v in (starts,levels,scores))

    def read(self,policy,known=None):
        if policy=='Given':
            a,l = self.repeat(pad([provided(int(q),*hint)
                                   for q,hint in zip(self.positions,known,strict=True)],self.q.device))
            z = self.dots(a,l)
        elif policy=='Full':
            a,l,z = self.full()
        elif policy=='Base':
            a,l,z = self.a,self.l,self.z
        elif policy in POLICIES:
            a,l,z = self.descend(policy)
        else:
            raise ValueError(policy)
        score = (z+l.float()*math.log(2.)).masked_fill(l<0,-torch.inf)
        v = self.vectors(a,l,1)
        y = torch.bmm(score.softmax(-1)[:,None],v).reshape(-1,256)
        return y,a,l


def layers(m,tokens):
    assert m.order is None and m.kind=='dense'
    x = m.embed(tokens)+tree.fold.crossed.sinusoid(m.width,tokens.device)[:tokens.shape[1]]
    for block in m.layers[:-1]:
        x = block(x,m.kind)
    final = m.layers[-1]
    z = final.qkv(final.norm1(x)).unflatten(-1,(-1,3,64))
    return x,z


def logits(m,x,y):
    layer = m.layers[-1]
    x = x+layer.out(y)
    x = x+layer.down(F.gelu(layer.up(layer.norm2(x)),approximate='tanh'))
    return F.linear(m.norm(x),m.embed.weight)
