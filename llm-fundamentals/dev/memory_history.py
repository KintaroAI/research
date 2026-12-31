"""F597 causal history. Truth and reference histories stay outside the keyed AVL."""
from itertools import combinations,product
from bisect import bisect_right
import math
import random
import time

import numpy as np

from memory_avl import Archive
from memory_covariance import ORIGINAL,WORDS

SIZES=(128,512,2048,8192,32768,131072)
FORMS=("original","reverse","verbs","direct")
METHODS=("bag","literal","peak","raw96","common96","common32")
MAX=131072


class Catalog:
    def __init__(self,fresh=False):
        self.seed=1597 if fresh else 597
        items,_,colors=WORDS if fresh else ORIGINAL
        self.pairs=list(product(combinations(items,2),combinations(colors,2)))
        rng=random.Random(self.seed)
        rng.shuffle(self.pairs)
        self.available=2*(len(self.pairs)-len(self.pairs)//8)
        self.count=len(self.pairs)*2
        self.order=[rng.randrange(2) for _ in range(self.count)]

    def facts(self,key):
        objects,colors=self.pairs[key//2]
        return [(colors[i],objects[i^(key&1)]) for i in range(2)]

    def text(self,key,form):
        order=self.order[key]^(form in ("verbs","reverse"))
        pairs=self.facts(key)[::1-2*order]
        if form=="direct":
            return " ".join(f"The {c} box holds the {v}." for c,v in pairs)
        verb="lies in" if form=="verbs" else "is in"
        return " ".join(f"The {v} {verb} the {c} box." for c,v in pairs)

    def stream(self,n,pilot=False):
        rng=random.Random(self.seed*100+int(pilot))
        ops=[]
        keys=[]
        by_key={}
        for j in range(n//2):
            # Semantic IDs belong only to the generator and reference scorer.
            first=2*rng.randrange(self.available//2)+rng.randrange(2)
            for code in (first,first^1):
                by_key.setdefault(code,[]).append(len(keys))
                keys.append(code)
            recent=j%2==0
            bound=len(keys) if recent else 2*rng.randint(1,max(1,(j+1)*3//4))
            # Pick a past meaning after the cutoff, not the other way round.
            positive=keys[rng.randrange(bound)]
            negative=rng.randrange(self.available,self.count)
            stamps=by_key[positive]
            k=bisect_right(stamps,bound-1)
            ref=stamps[k-1]
            ops.append((first,j//2%4,int(recent),bound-1,positive,negative,ref,int(k<len(stamps))))
        return np.asarray(ops,dtype=np.int32)


def summarize(ops,trace):
    first,form,recent,cut,pos,neg,answer,changed=ops.T
    found,absent,a,b,c,d,h=trace.T
    assert np.all(found<=cut) and np.all(absent<=cut)
    assert np.all(found>=-1) and np.all(absent>=-1)
    writes=np.stack([a,b],1).flatten()
    reads=np.stack([c,d],1).flatten()
    bound=2*math.ceil(math.log2(len(writes)+1))
    assert max(h.max(),reads.max(),writes.max())<=bound
    s=dict(n=len(ops),right=int((found==answer).sum()),miss=int((found<0).sum()),
           wrong=int(((found!=answer)&(found>=0)).sum()),false=int((absent>=0).sum()),
           changed=[int(((found==answer)&(changed==1)).sum()),int(changed.sum())],
           insert=[float(writes.mean()),int(writes.max())],read=[float(reads.mean()),int(reads.max())],
           height=int(h[-1]),bound=bound)
    for i,k in enumerate(FORMS):
        for r,period in ((0,"past"),(1,"now")):
            which=(form==i)&(recent==r)
            s[k+"."+period]=[int((found[which]==answer[which]).sum()),int(which.sum()),
                              int((absent[which]>=0).sum())]
    return s


def run_index(ops,addresses):
    """A call supplies exactly one address and one cutoff. Reference is never consulted."""
    ref=addresses[0]
    tree=Archive()
    log=[]
    stats={}
    start=time.perf_counter()
    for j,(first,f,_,cut,x,y,_,_) in enumerate(ops.tolist()):
        tree.add(ref[first],2*j)
        a=tree.last_visits
        tree.add(ref[first^1],2*j+1)
        b=tree.last_visits
        p=tree.before(addresses[f][x],cut)
        c=tree.last_visits
        q=tree.before(addresses[f][y],cut)
        log.append((-1 if p is None else p,-1 if q is None else q,a,b,c,tree.last_visits,tree.height))
        n=2*j+2
        if n in SIZES:
            stats[str(n)]=dict(height=tree.height,rotations=tree.rotations)
    elapsed=time.perf_counter()-start
    assert tree.size==len(ops)*2 and tree.validate()
    trace=np.array(log,dtype=np.int32)
    for k,r in stats.items():
        m=int(k)//2
        s=summarize(ops[:m],trace[:m])
        assert s["height"]==r["height"]
        r.update(s)
    return trace,stats,elapsed


def validate(ops,addresses,trace):
    # Independent predecessor accounting by insertion lists. O(n log n).
    history={}
    semantics={}
    for j,(op,record) in enumerate(zip(ops.tolist(),trace.tolist(),strict=True)):
        w,f,recent,cut,x,y,target,changed=op
        for n,key in enumerate((w,w^1)):
            history.setdefault(addresses[0][key],[]).append(2*j+n)
            semantics.setdefault(key,[]).append(2*j+n)
        assert cut<=j*2+1 and recent==int(cut==j*2+1)
        assert y not in semantics
        li=semantics[x]
        k=bisect_right(li,cut)
        assert k and target==li[k-1] and int(k!=len(li))==changed
        for q,answer in zip((x,y),record[:2]):
            stamps=history.get(addresses[f][q],[])
            k=bisect_right(stamps,cut)
            assert answer==(stamps[k-1] if k else -1)


def revision_fixture():
    tree=Archive()
    for stamp,x in enumerate([10,20,10,30,50,10]):
        tree.add(x,stamp)
    assert tree.before(10,3)==2 and tree.before(10,5)==5
    assert tree.before(10,1)==0 and tree.before(30,1) is None
    assert tree.validate()
    return 4
