"""F529. Pool two child messages into one vector shared across levels."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from recsa_partition import levels, search

ARMS=('Mean','Weight','Residual')


class Merge(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in ARMS[1:]
        self.weight=nn.Linear(128,1,bias=False)
        nn.init.zeros_(self.weight.weight)
        if arm=='Residual':
            self.output=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,128))
            nn.init.zeros_(self.output[-1].weight)
            nn.init.zeros_(self.output[-1].bias)
        else:
            self.output=None

    def forward(self,left,right,ratio=0.):
        u=F.normalize(left,dim=-1)
        v=F.normalize(right,dim=-1)
        alpha=(self.weight(u-v)+ratio).sigmoid()
        mean=alpha*left+(1-alpha)*right
        if self.output is None:
            return mean
        features=torch.cat((F.normalize(mean,dim=-1)*11.,(u-v).abs()*8.),-1)
        return mean+.1*mean.norm(dim=-1,keepdim=True)*self.output(features)


def fresh(arm):
    torch.manual_seed(5291)
    return Merge(arm).cuda()


def loss(model,k,q,labels):
    """Every internal summary predicts which child contains the old mention."""
    b,_,d=k.shape
    costs=[]
    while k.size(1)>2:
        x,y=k.unflatten(1,(-1,2)).unbind(2)
        k=(x+y)*.5 if model is None else model(x,y)
        labels=labels//2
        logits=(q@F.normalize(k,dim=-1).transpose(1,2))/.07
        costs.append(F.cross_entropy(logits.flatten(0,1),labels.flatten()))
    return torch.stack(costs)


def messages(model,path):
    """Build a ragged tree bottom up. Each nontrivial node gets one message."""
    x=torch.tensor(path[-1][1],dtype=torch.float32,device='cpu')
    count=x.new_ones((len(x),1))
    vectors=[path[-1][1]]
    for child,_ in reversed(path[1:]):
        a,b=torch.as_tensor(child).unbind(1)
        left,right=count[a],count[b.clamp_min(0)]
        valid=(b>=0).unsqueeze(-1)
        u,v=x[a],x[b.clamp_min(0)]
        merged=model(u,v,(left/right).log()) if model is not None else (u*left+v*right)/(left+right)
        x=torch.where(valid,merged,u)
        count=torch.where(valid,left+right,left)
        vectors.append(torch.where(count>1,F.normalize(x,dim=1),x).double().numpy())
    return vectors[::-1]


def replace(path,vectors,damage=False):
    out=[]
    for i,((links,old),new) in enumerate(zip(path,vectors,strict=True)):
        assert old.shape==new.shape and np.isfinite(new).all()
        if i==len(path)-1:
            np.testing.assert_array_equal(new,old)
        elif damage:
            sibling=links[links[:,1]>=0]
            new=new.copy()
            new[sibling]=new[sibling[:,::-1]]
        out.append((links,new))
    return out


def banks(keys,n=131072,v=4096):
    """Associate a unique candidate set with each 128 positives. No label order cues."""
    rng=np.random.default_rng(5291)
    n_true=n+v
    first=n_true
    rows=[]
    for size,offset,lo,hi in [(n,0,first,len(keys)-16000),(v,n,len(keys)-16000,len(keys))]:
        for pos in (rng.permutation(size)+offset).reshape(-1,128):
            neg=rng.choice(hi-lo,size=384,replace=False)+lo
            rows.append(np.r_[pos,neg][rng.permutation(512)])
    raw=np.stack(rows)
    assert np.array_equal(np.sort(raw[raw<n_true]),np.arange(n_true))
    assert np.all(raw[:1024][raw[:1024]>=n_true]<len(keys)-16000)
    assert np.all(raw[1024:][raw[1024:]>=n_true]>=len(keys)-16000)
    ix=[]
    for row in raw:
        _,order=levels(keys[row],'Group',0)
        ix.append(order)
    perm=np.array(ix)
    packed=np.take_along_axis(raw,perm,1)
    label=np.where(packed<n_true)[1].reshape(-1,128)
    return raw,packed,label


def schedule():
    rng=np.random.default_rng(5292)
    return np.stack([rng.permutation(1024) for _ in range(16)]).reshape(-1,4)


def decision(delta,first,relative):
    if delta[0]<15 or first<-5 or relative>1.02:
        return 'negative'
    return 'success' if delta[1]>0 else 'inconclusive'


def describe(fields,raw):
    visits=np.diff(fields['borders'])
    base=raw['Mean_work'].sum()
    sample=np.random.default_rng(5292).integers(384,size=(5000,384))
    results={}
    def interval(a,b):
        delta=a.astype(int)-b
        return [int(delta.sum()),*np.percentile(delta[sample].sum(1),[2.5,97.5]).tolist()]
    for arm in ['Mean','Weight','Residual','Damaged']:
        ix=raw[arm+'_idx']
        pos=fields['positions'][ix]
        hit=(pos//8==fields['cue'][:,None]//8)
        top=hit[:,0]
        enough=hit.any(1)
        if arm=='Mean':
            prev,prev_top=enough,top
        work=int(raw[arm+'_work'].sum())
        same=(ix==fields['Hard_Scan'][:,0,None]).any(1)
        gain,first=interval(enough,prev),interval(top,prev_top)
        results[arm]=dict(hits=int(top.sum()),eight=int(enough.sum()),exact=int((pos[:,0]==fields['cue']).sum()),
           overlap=int((top&fields['oracle']).sum()),scan_leaf=int(same.sum()),work=work,added=int((enough&~prev).sum()),
           lost=int((prev&~enough).sum()),gain=gain,first=first,relative=float(work/base),scan=int(visits.sum()),
           decision=decision(gain,first[0],work/base) if arm in ARMS[1:] else 'control')
    return results
