"""F598. Compare actual answers after an indexed return with supplied-record controls."""
import json
from pathlib import Path
import sys
import time

import torch

import memory_metrics as mm
from memory_interruptions import Values,search,schedule,ARMS,stale_fixture
from memory_fingerprints import selector
from memory_reader import Reader,START,END,save,load
from memory_bridge import Interface
from memory_ground import Compact
from memory_boxes import question
from memory_conclusion import checksum
from memory_address import Questions
from memory_fetch import digest

SPEC=Path(__file__).resolve().parents[1]/"tasks/00586-memory-recall.json"
VERSUS=("supplied","bag","latest","discrete","common96","literal")


class Return:
    def __init__(self,reader,rows):
        self.reader=reader
        self.rows=rows
        self.choices={"forward":torch.tensor([[reader.single(v) for v in r["names"]] for r in rows],device="cuda")}
        self.compact=Compact(Interface(reader))
        self.tail=self.embed([question(r["query"],False)+END for r in rows])

    def embed(self,texts):
        return self.reader.embed(self.reader.tokens(texts))

    def answer(self,arm,current,bank,indices):
        n=len(self.rows)
        if arm=="full":
            x=self.embed([START+r["left"]+"\n"+r["right"]+"\n"+question(r["query"],False)+END
                          for r in self.rows])
            return Questions.forecast(self,x,"forward",arm)
        # Missing history leaves only the current input and its question.
        def context(first,second,ix):
            parts=[self.compact.io.begin.expand(len(ix),-1,-1),self.compact.render(first)]
            if second is not None:
                parts.append(self.compact.render(second))
            return torch.cat([*parts,self.tail[ix]],1)

        found=[j for j,v in enumerate(indices) if v is not None]
        missing=[j for j,v in enumerate(indices) if v is None]
        for known,which in ((True,found),(False,missing)):
            if not which:
                continue
            history=None
            if known:
                values=bank[[indices[j] for j in which]]
                history=self.reader.embed(values.long()) if values.dtype==torch.int32 else values
            x=context(current[which],history,which)
            if len(which)==n:
                return Questions.forecast(self,x,"forward",arm)
            for offset in range(0,len(which),64):
                sel=which[offset:offset+64]
                y=self.reader.logits(x[offset:offset+64])
                pairs=y.gather(1,self.choices["forward"][sel]).tolist()
                ids=y.argmax(-1).tolist()
                for i,p,t in zip(sel,pairs,ids,strict=True):
                    self.rows[i]["arms"][arm]=dict(logits=p,top=self.reader.tokenizer.decode([t]),positions=x.shape[1])
        counts=mm.scores(self.rows,arm)
        ok=mm.hits(self.rows,arm).reshape(-1,8)
        order={}
        for name,same in (("same",True),("opposite",False)):
            subset=ok[[(r["order_a"]==r["order_b"])==same for r in self.rows[::8]]]
            order[name]=[int(subset.sum()),subset.size,int(subset.all(1).sum()),len(subset)]
        counts["order"]=order
        return counts


def delivered(rows,arm):
    ok=mm.hits(rows,arm).flatten()
    items=[r["refs"][arm] for r in rows]
    found=[x is not None for x in items]
    exact=[x==r["truth"] for x,r in zip(items,rows,strict=True)]
    both=(ok & exact).reshape(-1,8)
    return [sum(found),sum(exact),int(both.sum()),int(both.all(1).sum())]


def evaluate(reader,m,fresh,pilot):
    sources,rows=schedule("pilot" if pilot else "test",fresh)
    stats=search(reader,m,fresh,sources,rows)
    writer=Values(reader,m)
    raw=[x[1] for x in sources]
    continuous,discrete=writer.encode(raw)
    cues,unused=writer.encode([r["left"] for r in rows],False)
    truth=[r["truth"] for r in rows]
    # Receipt at supplied indices is identical to a fresh independent write.
    check,ids=writer.encode([r["right"] for r in rows])
    assert torch.equal(check,continuous[truth]) and torch.equal(ids,discrete[truth])
    assert torch.equal(cues,cues[torch.arange(len(rows))^5])
    assert torch.equal(continuous[truth],continuous[[truth[i^6] for i in range(len(rows))]])
    qa=Return(reader,rows)
    scores={}
    for arm in ARMS:
        if pilot and arm not in ("full","supplied","hold_a","hold_b"):
            continue
        first=cues
        refs=truth if arm in ("hold_a","hold_b","full") else [r["refs"][arm] for r in rows]
        if arm=="hold_a":
            first=cues[torch.arange(len(rows))&~2]
        if arm=="hold_b":
            refs=[truth[i&~1] for i in range(len(rows))]
        bank=discrete if arm=="discrete" else continuous
        scores[arm]=s=qa.answer(arm,first,bank,refs)
        if arm in rows[0]["refs"]:
            s["delivered"]=delivered(rows,arm)
            print(arm,"delivered",s["delivered"],"rows",s["rows"],"groups",s["groups"])
    for k,b in (("hold_a",2),("hold_b",1)):
        assert scores[k]["groups"]==0 and scores[k]["rows"]<=len(rows)//2
        assert all(r["arms"][k]==rows[i&~b]["arms"]["supplied"] for i,r in enumerate(rows))
    result=dict(scores=scores,costs=stats,soft=checksum(continuous),discrete=checksum(discrete),
                n=len(sources),continuous_bytes=continuous.numel()*continuous.element_size(),
                discrete_bytes=discrete.numel()*discrete.element_size())
    if not pilot:
        result["gain"]={k:mm.delta(rows,"peak",k) for k in VERSUS}
    return result,sources,rows


@torch.no_grad()
def main(stage,model,folder,data):
    pilot=stage=="pilot"
    verify=stage=="verify"
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    reader=Reader(model)
    if not pilot:
        pre=load(out/"preflight.json")
        assert pre["gpu"]==reader.info["gpu"] and digest(SPEC)==pre["spec_sha256"]
    m=selector(data)
    results={}
    def archive(name,x):
        p=out/(name+".json")
        if verify:
            assert load(p)==json.loads(json.dumps(x,allow_nan=False)),name
        else:
            save(p,x)
    start=time.perf_counter()
    checks=[]
    def add(group,count,value=0,metric="errors"):
        checks.append(dict(group=group,count=count,value=value,metric=metric))
    upper=0
    for tag in ("known","new"):
        print(tag)
        result,sources,rows=evaluate(reader,m,tag=="new",pilot)
        results[tag]=result
        upper+=sum(r["refs"]["bag"]==r["truth"] for r in rows)
        if not pilot:
            archive(tag+"-sources",sources)
            archive(tag+"-rows",rows)
    if pilot:
        add("interface",512)
        add("causal",512)
        add("literal",512,1,"accuracy")
        add("bag",512,upper/512,"accuracy")
        for arm in ("full","supplied"):
            t=results["known"]["scores"][arm]
            add(arm,256,t["rows"]/256,"accuracy")
            add(arm,32,t["groups"],"complete")
        add("held",128)
        add("fixtures",stale_fixture())
        print(checks)
        archive("preflight",dict(observations=checks,results=results,spec_sha256=digest(SPEC),**reader.info))
    else:
        archive("results",results)
        if not verify:
            archive("time",dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                                 **reader.info))
        print("Replayed" if verify else "Recorded","all records, values, scores and addresses")


if __name__=="__main__":
    main(*sys.argv[1:])
