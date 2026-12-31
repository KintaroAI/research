"""Read local keys and joint answers on the same frozen F590 panel."""
import torch
import numpy as np

import memory_boxes as boxes
import memory_metrics as mm
from memory_reader import START,END
from memory_ground import Compact
from memory_transfer import Panel,render
from memory_geometry import unit_vectors,compare,summarize
from memory_alignment import OBJECTIVES,choices
from memory_covariance import SEEDS,ORIGINAL,WORDS,Vocabulary,emit


def records(split,form):
    rows=list(boxes.rows(split,"inverse"))
    for r in rows:
        if form=="unseen":
            for field,src,dst in zip(("objects","names","colors"),ORIGINAL,WORDS):
                r[field]=[dst[src.index(x)] for x in r[field]]
            r["query"]=r["objects"][r["q"]]
            r["left"],r["right"]=boxes.facts(r,r["a"],r["b"],"inverse")
        else:
            r["left"],r["right"]=render(r,form)
    return rows


def targets(r,role):
    key="objects" if role=="left" else "names"
    j="a" if role=="left" else "b"
    ix=r["order_"+j]
    return [[r["colors"][k],r[key][k^r[j]]] for k in (ix,1-ix)]


class Sources:
    def __init__(self,reader,rows,role):
        self.texts=sorted({r[role] for r in rows})
        # Exactly the F594 table of frozen input embeddings. One score
        # per word. No cross-record normalization or attention.
        self.v=Vocabulary(reader,[r[k] for r in rows for k in ("left","right")])
        self.ids=self.v.encode(self.texts)
        mapping={x:i for i,x in enumerate(self.texts)}
        self.refs=torch.tensor([mapping[r[role]] for r in rows],device="cuda")
        expect={r[role]:targets(r,role) for r in rows}
        self.labels=[expect[x] for x in self.texts]
        assert all(expect[r[role]]==targets(r,role) for r in rows)

    def project(self,model):
        if model is None:
            words=self.labels
            truth=torch.tensor([[[self.v.lookup[w] for w in pair] for pair in group]
                                for group in words],device="cuda")
            vec=self.v.oracle(self.ids,truth).bfloat16()
        else:
            vec,words=emit(self.v,model,self.texts,self.ids)
        out={}
        for name,flip in (("expected",False),("reversed",True)):
            good=torch.tensor([[[a[k]==b[k^flip] for k in range(2)] for a,b in zip(yp,yt)]
                              for yp,yt in zip(words,self.labels)])
            out[name]=good[self.refs.cpu()].float().mean((0,1)).tolist()
        return vec[self.refs],dict(out,tokens=dict(zip(self.texts,words)))


class Questions:
    def forecast(self,x,direction,arm):
        # F590 by_order parses inverse English. Use the same underlying
        # facts for that recount, keeping changed strings for reads and audit.
        from types import SimpleNamespace
        canonical=[]
        for r in self.rows:
            a,b=boxes.facts(r,r["a"],r["b"],"inverse")
            canonical.append(dict(r,left=a,right=b,arms=r.setdefault("arms",{})))
        view=SimpleNamespace(reader=self.reader,rows=canonical,choices=self.choices)
        return Panel.forecast(view,x,direction,arm)

    def __init__(self,compact,split,form):
        self.compact=compact
        self.reader=compact.io.reader
        self.rows=records(split,form)
        self.choices={"forward":torch.tensor([[self.reader.single(n) for n in r["names"]]
                                             for r in self.rows],device="cuda")}
        self.sources={k:Sources(self.reader,self.rows,k) for k in ("left","right")}
        self.tail=self.embed([boxes.question(r["query"],False)+END for r in self.rows])

    def embed(self,strings):
        return self.reader.embed(self.reader.tokens(strings))

    def encoded(self,model):
        v=[self.compact.io.begin.expand(len(self.rows),-1,-1)]
        trace={}
        for role,src in self.sources.items():
            vec,trace[role]=src.project(model)
            v.append(self.compact.render(vec))
        return torch.cat([*v,self.tail],1),trace

    def text(self,kind):
        x=self.embed([START+boxes.prompt(r,False,kind)+END for r in self.rows])
        if kind=="compact":
            assert torch.equal(self.encoded(None)[0],x)
        return self.forecast(x,"forward",kind)


def address(rows,model):
    stats={}
    raw=[]
    for role in ("left","right"):
        sources=sorted({r[role] for r in rows.rows})
        tasks={tag:[(s,*choices(s,role,tag)) for s in sources] for tag in OBJECTIVES}
        texts=sorted({s for group in tasks.values() for triplet in group for s in triplet})
        ix={v:i for i,v in enumerate(texts)}
        v=Vocabulary(rows.reader,texts)
        slots,_=emit(v,model,texts,v.encode(texts))
        x=slots.double().cpu()
        index=unit_vectors(x[:,0]*x[:,1]+x[:,2]*x[:,3])
        for tag,group in tasks.items():
            ids=torch.tensor([[ix[x] for x in t] for t in group])
            records=[dict(source=a,same=b,swapped=c,product=d,task=tag,role=role)
                     for (a,b,c),d in zip(group,compare(index,ids),strict=True)]
            stats[role+"."+tag]=summarize(records,("product",))["product"]
            raw.extend(records)
    return stats,raw


def gains(rows):
    def agg(kind):
        return np.array([mm.hits(rows,kind+str(seed)).all((1,2,3)) for seed in SEEDS]).mean(0)
    delta=agg("paired")-agg("shuffled")
    means=np.random.default_rng(5960).choice(delta,(5000,len(delta))).mean(1)
    return [delta.mean().item(),*np.quantile(means,(.025,.975)).tolist()]
