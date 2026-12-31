"""F596. Learn a shared address from adjacent records. No answer, question or parser."""
from collections import Counter
import random

import torch
from torch.nn import functional as F

from memory_pool import Selector, Vocabulary, weight, split
import memory_boxes as boxes

SEEDS=(596,597,598)
FORMS=("base","verb_ab","direct_ab","unseen")
WORDS=(
    "rock map phone apple flower cap sword bag fork shirt cookie chair watch letter ticket gift".split(),
    "Sarah David Lisa Jeff Joe James June Eric Susan Adam Mary Paul Andy Chris Dan Alex".split(),
    "purple brown gold silver gray lime cyan cream".split())
ORIGINAL=(boxes.OBJECTS,boxes.PEOPLE,boxes.COLORS)
METHODS=tuple(f"{kind}{seed}" for seed in SEEDS for kind in ("paired","shuffled"))+(
    "counts","uncoupled","lexical")


def strings():
    rng=random.Random(596)
    for scene in boxes.scenes("train",4096):
        yield boxes.facts(scene,rng.randrange(2),rng.randrange(2),"inverse")


def words(x):
    return set(w for clause in split(x) for w in clause)


def counting(pairs):
    left,right,both=Counter(),Counter(),Counter()
    for x,y in pairs:
        a,b=words(x),words(y)
        left.update(a)
        right.update(b)
        both.update(a & b)
    n=len(pairs)
    return {w:n*both[w]-left[w]*right[w] for w in sorted(left.keys()|right.keys())}


def choose(counts,texts):
    # Fallback to first word among ties. One record at a time.
    results=[]
    for text in texts:
        s=split(text)
        chosen=[]
        for i,line in enumerate(s):
            private=[w for w in line if w not in s[1-i]]
            if len(private)!=2:
                raise ValueError("the counting baseline needs two changing words")
            chosen.append(sorted(private,key=lambda w:-counts.get(w,0)))
        results.append(chosen)
    return results


def emit(vocab,model,texts,ids):
    """Return slots and highest-weight words for diagnosis after the independent write."""
    if isinstance(model,dict):
        selected=choose(model,texts)
        index=torch.tensor([[[vocab.lookup[w] for w in pair] for pair in item]
                            for item in selected],device=ids.device)
        return vocab.oracle(ids,index).bfloat16(),selected
    vectors,att=vocab.select(model,ids)
    maxima=ids.gather(-1,att.argmax(-1)).tolist()
    return vectors.bfloat16(),[[[vocab.words[k] for k in pair] for pair in item] for item in maxima]


def terms(distribution):
    """Batch, record, clause, slot, word. Clause order is immaterial."""
    shared=distribution[:,:,:,0].mean(2)
    a,b=shared.unbind(1)
    cov=(a*b).sum(1).mean()-(a.mean(0)*b.mean(0)).sum()
    overlap=distribution.prod(3).sum(-1).mean()
    one,two=distribution.unbind(2)
    distinguish=.5*(one-two).square().sum(-1).mean()
    return torch.stack((overlap,distinguish,cov))


def objective(distribution):
    overlap,contrast,cov=terms(distribution)
    return overlap-contrast-4*cov


def initialize(seed):
    torch.manual_seed(seed)
    model=Selector().cuda()
    return model,torch.optim.AdamW(model.parameters(),lr=.0003,fused=True)


class Train:
    def __init__(self,reader):
        pairs=list(strings())
        data=[v for r in pairs for v in r]
        rng=random.Random(5961)
        p=list(range(len(pairs)))
        rng.shuffle(p)
        self.paired=pairs
        self.shuffled=[(a,pairs[j][1]) for (a,b),j in zip(pairs,p,strict=True)]
        assert sorted(x for _,x in pairs)==sorted(x for _,x in self.shuffled)
        self.v=Vocabulary(reader,data)
        self.ids=self.v.encode(data).view(len(pairs),2,2,-1)
        self.order=torch.tensor(p,device="cuda")
        n=len(self.v.words)
        self.onehot=torch.cat([torch.eye(n,device="cuda"),torch.zeros((1,n),device="cuda")])

    def update(self,model,opt,shuffled,index):
        opt.zero_grad(set_to_none=True)
        other=self.order[index] if shuffled else index
        ids=torch.stack([self.ids[index,0],self.ids[other,1]],1)
        p=weight(model(self.v.values[1]),ids)
        distribution=p@self.onehot[ids]
        loss=objective(distribution)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        return torch.stack([loss.detach(),norm,*terms(distribution.detach())])


def fixtures():
    # Four word IDs, two fixtures. Each clause has unique first and second roles.
    x=torch.tensor([[[[0,1],[2,3]],[[2,3],[0,1]]],[[[1,0],[3,2]],[[1,0],[3,2]]]])
    z=F.one_hot(x,4).double()
    assert torch.equal(terms(z),torch.tensor([0.,1.,.25],dtype=z.dtype))
    y=z.clone()
    y[:,1]=y[:,1].flip(0)
    assert objective(y)>objective(z)
    assert terms(torch.ones_like(z)/4)[2]==0
    y=z.clone()
    y[:,:,:,1]=y[:,:,:,0]
    assert objective(y)>objective(z)
    assert objective(z.flip(2))==objective(z)
    # Explicit scalar covariance, both local terms, no tensor operations.
    random_p=torch.rand(3,2,2,2,7,generator=torch.Generator().manual_seed(596),dtype=torch.double).softmax(-1)
    u=random_p.tolist()
    s=0
    for w in range(7):
        for ex in u:
            for a,b in ex:
                s+=(a[0][w]*a[1][w]+b[0][w]*b[1][w])/12
                s-=sum((x[w]-y[w])**2 for x,y in zip(a,b))/24
        a,b=[[sum(t[0][w] for t in ex[i])/2 for ex in u] for i in range(2)]
        s-=4*(sum(x*y for x,y in zip(a,b))/3-sum(a)*sum(b)/9)
    assert abs(objective(random_p).item()-s)<1e-10
    return 6
