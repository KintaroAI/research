"""Fixed-width lexical and soft addresses for ordered histories of brief records."""
from pathlib import Path
import time

import numpy as np
import torch

from memory_pool import Vocabulary,split,pool,Selector,weight
from memory_fetch import digest
from memory_history import METHODS,FORMS

CHECKPOINT="a988c096120a3053c866b342aadee6c2e0b9dca2abab3090b02de77f1e6aca89"


def selector(data):
    p=Path(data)/"exp_00596/001_covariance/paired596.pt"
    assert digest(p)==CHECKPOINT
    m=Selector().cuda().eval().requires_grad_(False)
    m.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    return m


def literal(text):
    """Best simple foil. Preserve co-occurrence within each sentence."""
    x,y=map(set,split(text))
    if len(x-y)!=2 or len(y-x)!=2:
        raise ValueError("expected two variable words per clause")
    return tuple(sorted([tuple(sorted(x-y)),tuple(sorted(y-x))]))


def identity(x):
    return sum(x,())


def projection():
    return torch.randn(2048,96,generator=torch.Generator().manual_seed(5972)).cuda()


class Encoder:
    def __init__(self,reader,m,catalog):
        # Read-only lookup table. Every word is embedded and scored independently.
        # List all words in this grammar once, without occurrence counts.
        sample=[catalog.text(i%catalog.count,f) for i,f in enumerate(FORMS)]
        values=set(w for text in sample for s in split(text) for w in s)
        values.update(w for x,y in catalog.pairs for w in (*x,*y))
        self.v=Vocabulary(reader,sorted(w+"." for w in values))
        self.v.width=7
        self.word_ids={w:reader.single(" "+w) for w in self.v.words}
        self.ids=torch.tensor([self.word_ids[w] for w in self.v.words],device="cuda")
        self.logits=m(self.v.values[1])
        self.planes=projection().double()

    @torch.no_grad()
    def batch(self,texts):
        literal_keys=[identity(tuple(tuple(self.word_ids[w] for w in pair)
                                     for pair in literal(s))) for s in texts]
        raw=self.v.encode(texts)
        p=weight(self.logits,raw)
        top=self.ids[raw.gather(-1,p.argmax(-1))].tolist()
        lexical=[tuple(sorted(x)) for x in literal_keys]
        peak=[identity(tuple(sorted(map(tuple,x)))) for x in top]
        def bits(slots):
            v=slots.bfloat16().float()
            z=v[:,0]*v[:,1]+v[:,2]*v[:,3]
            # Sum identical products in double precision. A last-bit change
            # around zero would select a different address.
            code=(z.to(self.planes.dtype)@self.planes>=0).cpu().numpy()
            packed=np.packbits(code,axis=1)
            return [int.from_bytes(row.tobytes(),"big") for row in packed]
        mixed=bits(pool(self.v.values,raw,p))
        common=bits((p@self.v.values[1,raw]).flatten(1,2))
        return dict(bag=lexical,literal=literal_keys,peak=peak,raw96=mixed,
                    common96=common,common32=[k>>64 for k in common])

    def encode(self,texts,batch=256):
        out={k:[] for k in METHODS}
        for i in range(0,len(texts),batch):
            result=self.batch(texts[i:i+batch])
            for k in METHODS:
                out[k].extend(result[k])
        return out

    def prepare(self,catalog,ops,pilot):
        ids=sorted({i for w,_,_,_,x,y,_,_ in ops.tolist() for i in (w,w^1,x,y)})
        count=catalog.count
        out={m:[[None]*count for _ in FORMS] for m in METHODS}
        start=time.perf_counter()
        for k,f in enumerate(FORMS):
            texts=[catalog.text(i,f) for i in ids]
            if any(literal(s)!=tuple(sorted(tuple(sorted(p)) for p in catalog.facts(i)))
                   for i,s in zip(ids,texts)):
                raise ValueError("changed meaning")
            values=self.encode(texts)
            for name,a in values.items():
                for i,r in zip(ids,a,strict=True):
                    out[name][k][i]=r
        seconds=time.perf_counter()-start
        # Actually encode the ordered stream again in a different batch layout.
        # Time all methods together, with no record-level cache.
        trace=[(form,i) for w,k,_,_,x,y,_,_ in ops[:1024].tolist()
               for form,i in ((0,w),(0,w^1),(k,x),(k,y))]
        start=time.perf_counter()
        fresh=self.encode([catalog.text(i,FORMS[f]) for f,i in trace],batch=64)
        elapsed=time.perf_counter()-start
        for name,raw in fresh.items():
            assert raw==[out[name][f][i] for f,i in trace],name
        return out,dict(cached=seconds,forms=4*len(ids),stream=elapsed,queries_and_writes=len(trace))


def geometry(keys,active):
    summary={}
    for arm,n in (("common32",32),("common96",96),("raw96",96)):
        table=keys[arm]
        ids=[i for i in range(len(table[0])) if table[0][i] is not None]
        base={table[0][i] for i in ids if i<active}
        report=dict(distinct=len(base),active=sum(i<active for i in ids))
        for j,k in enumerate(FORMS):
            flips=[(table[0][i]^table[j][i]).bit_count() for i in ids]
            report[k]=[flips.count(0),len(ids),sum(flips)/(n*len(flips))]
        summary[arm]=report
    return summary
