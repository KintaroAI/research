"""F598. Two visits per activity, distractor writes and fixed chronological retrieval."""
from itertools import product
import random
import math

import torch

import memory_boxes as boxes
from memory_address import records
from memory_covariance import WORDS,ORIGINAL
from memory_history import Archive,Catalog
from memory_fingerprints import Encoder,literal

LENGTH=128
KEYS=("literal","peak","bag","common96")
ARMS=("full","supplied","literal","peak","discrete","bag","common96","latest","hold_a","hold_b")


def distractor(rng,lists,exclude):
    def two(values):
        return rng.sample(values,2)
    items=two(lists[0])
    while set(items)==exclude:
        items=two(lists[0])
    scene=dict(objects=items,names=two(lists[1]),colors=two(lists[2]),
               order_a=rng.randrange(2),order_b=rng.randrange(2))
    return boxes.facts(scene,0,0,"inverse")


def schedule(split,fresh):
    rows=records(split,"unseen" if fresh else "base")
    rng=random.Random((1598 if fresh else 598)*100+int(split=="test"))
    n=len(rows)//8
    earlier=[rng.randrange(2) for _ in range(n)]
    sources=[]
    for turn in range(2):
        for scene in rng.sample(range(n),n):
            v=earlier[scene]^turn
            positions=rng.sample(range(LENGTH-32),2)
            start=len(sources)
            for j in range(LENGTH):
                if j in positions:
                    a=positions.index(j)
                    b=v^a
                    r=rows[scene*8+2*a+b]
                    pair=r["left"],r["right"]
                else:
                    pair=distractor(rng,WORDS if fresh else ORIGINAL,set(rows[scene*8]["objects"]))
                sources.append(pair)
            for q,a in product(range(2),repeat=2):
                b=a^v
                r=rows[scene*8+4*q+2*a+b]
                r.update(cutoff=len(sources)-1,visit=turn,truth=start+positions[a])
    for r in rows:
        assert sources[r["truth"]]==(r["left"],r["right"])
        assert r["cutoff"]-r["truth"]>=32
        r["order_a"]^=1
        r["left"]=boxes.facts(r,r["a"],r["b"],"inverse")[0].replace(" is in "," lies in ")
        assert literal(r["left"])==literal(sources[r["truth"]][0])
        assert not set(r["left"].replace(".","").split())&set(r["names"])
    assert len(sources)==n*256
    return sources,rows


def locate(keys,queries,cutoffs):
    """Only encoded cues and cutoffs reach the index. No expected answers."""
    results=[{} for _ in cutoffs]
    costs={}
    for name in KEYS:
        tree=Archive()
        at=0
        visits=[]
        writes=[]
        for row in sorted(range(len(cutoffs)),key=cutoffs.__getitem__):
            while at<=cutoffs[row]:
                tree.add(keys[name][at],at)
                writes.append(tree.last_visits)
                at+=1
            results[row][name]=tree.before(queries[name][row],cutoffs[row])
            visits.append(tree.last_visits)
        assert tree.size==len(keys[name]) and tree.validate()
        assert max(visits+writes)<=2*math.ceil(math.log2(at+1))
        costs[name]=dict(writes=at,reads=len(visits),height=tree.height,
                         average_read=sum(visits)/len(visits),max_read=max(visits),
                         average_insert=sum(writes)/len(writes),max_insert=max(writes))
    return results,costs


def check_timeline(sources,rows):
    last={}
    at=0
    for r in sorted(rows,key=lambda x:x["cutoff"]):
        while at<=r["cutoff"]:
            last[literal(sources[at][0])]=at
            at+=1
        assert last[literal(r["left"])]==r["truth"]==r["refs"]["literal"]
        assert all(t is None or 0<=t<=r["cutoff"] for t in r["refs"].values())


def search(reader,selector,fresh,sources,rows):
    e=Encoder(reader,selector,Catalog(fresh))
    keys=e.encode([s[0] for s in sources])
    queries=e.encode([r["left"] for r in rows])
    results,costs=locate(keys,queries,[r["cutoff"] for r in rows])
    for r,result in zip(rows,results,strict=True):
        result.update(latest=r["cutoff"],supplied=r["truth"],discrete=result["peak"])
        r["refs"]=result
    check_timeline(sources,rows)
    return costs


class Values:
    def __init__(self,reader,selector):
        # Fixed embedding cache. Selection and token conversion have no state.
        from memory_pool import Vocabulary
        function="The the lies in is with box".split()
        universe=sorted(set(function+[w for group in (*ORIGINAL,*WORDS) for w in group]))
        self.v=Vocabulary(reader,[w+"." for w in universe])
        self.v.width=7
        self.logits=selector(self.v.values[1])
        self.start=torch.tensor([reader.single(c) if c in ORIGINAL[2]+WORDS[2] else -1
                                 for c in universe],device="cuda")
        # Whole-word ID at the beginning of a record, for the discrete control.
        for j,w in enumerate(universe):
            code=reader.tokenizer.encode(w,add_special_tokens=False)
            if len(code)==1:
                self.start[j]=code[0]
        self.spaced=torch.tensor([reader.single(" "+w) for w in universe],device="cuda")

    def encode(self,texts,store_ids=True):
        from memory_pool import weight,pool
        continuous,discrete=[],[]
        for offset in range(0,len(texts),256):
            ids=self.v.encode(texts[offset:offset+256])
            p=weight(self.logits,ids)
            continuous.append(pool(self.v.values,ids,p).bfloat16())
            if not store_ids:
                continue
            words=ids.gather(-1,p.argmax(-1))
            k=words.flatten(1)
            tokens=self.spaced[k]
            tokens[:,0]=self.start[k[:,0]]
            if torch.any(tokens<0):
                raise ValueError("cannot store a multi-token word as one ID")
            discrete.append(tokens.to(torch.int32))
        return torch.cat(continuous),torch.cat(discrete) if store_ids else None


def stale_fixture():
    import memory_metrics as mm
    sources,rows=schedule("pilot",False)
    for r in rows:
        r["refs"]={"literal":r["truth"]}
    check_timeline(sources,rows)
    later=next(r for r in rows if r["visit"]==1)
    later["refs"]["literal"]=later["truth"]=rows[rows.index(later)^1]["truth"]
    try:
        check_timeline(sources,rows)
    except AssertionError:
        return mm.fixtures(list(boxes.rows("pilot","inverse",1)))+1
    raise AssertionError("accepted stale memory")
