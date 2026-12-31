"""F595 supplementary control. Supply English to the two owner calls only."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

import memory_cities as mc
from memory_boxes import question
from memory_conclusion import Join,write
from memory_reader import START,END,Reader,save,load
from memory_reuse import Prompts,clock


class Original(Join):
    def sources(self,records):
        self.prefix=self.embed([START+r["left"]+"\n"+r["right"]+"\n" for r in records])

    def owner_prompts(self,a,b):
        queries=self.owner_query(a[:,1::2].reshape(-1,1,2048))
        return torch.cat([self.prefix.repeat_interleave(2,0),queries],1)


def difference(rows,arm,against):
    def rates(k):
        return mc.hits(rows,k).all(3).mean((1,2))
    values=rates(arm)-rates(against)
    draws=np.random.default_rng(5950).choice(values,(5000,len(values))).mean(1)
    return [float(values.mean()),*np.quantile(draws,(.025,.975)).tolist()]


def produce(join,split,data):
    old=list(mc.old_cases(split))
    a,b=write(old,join.reader,data)
    join.sources(old)
    expected=join.embed([START+r["left"]+"\n"+r["right"]+"\n"+question(obj,False)+END
                         for r in old for obj,_ in mc.entities(r)])
    actual=join.owner_prompts(a,b)
    similarity=float(F.cosine_similarity(expected.float(),actual.float(),dim=-1).min())
    assert similarity>.999
    start=clock()
    slots,details,sweep=join.sweep(old,a,b)
    seconds=clock()-start
    result=dict(sweep,similarity=similarity)
    print(split,result)
    return old,slots,details,result,seconds


@torch.no_grad()
def run(model,folder,data,verify):
    out=Path(folder)
    dst=out/"matched"
    dst.mkdir(exist_ok=True)
    setup=load(out/"preflight.json")
    join=Original(Reader(model))
    assert setup["gpu"]==join.reader.info["gpu"]
    summary={}
    def archive(k,value):
        p=dst/(k+".json")
        if verify:
            assert load(p)==value,k
        else:
            save(p,value)
    pilot=produce(join,"pilot",Path(data))[3]
    archive("pilot",pilot)
    assert pilot["accuracy"]>=.8
    old,slots,details,summary["sweep"],seconds=produce(join,"test",Path(data))
    archive("sweep",details)
    rows=list(mc.later("test",old))
    saved=load(out/"rows.json")
    for item,base in zip(rows,saved,strict=True):
        assert item=={k:v for k,v in base.items() if k!="arms"}
    p=Prompts(join,old,rows)
    p.questions(setup["hint"])
    stats=dict(sweep=seconds)
    for arm,vec in slots.items():
        start=clock()
        tag="original_"+arm
        summary[tag]=p.forecast(tag,join.render(vec,setup["style"]))
        stats[tag]=clock()-start
        for r,b in zip(rows,saved,strict=True):
            b["arms"][tag]=r["arms"][tag]
        summary[tag]["gain"]={k:difference(saved,tag,k) for k in ("soft","hard","english","compact")}
    archive("rows",rows)
    archive("results",summary)
    if not verify:
        save(dst/"time.json",stats)
    print("Replayed supplementary control" if verify else "Recorded supplementary control",summary)


if __name__=="__main__":
    run(*sys.argv[1:4],sys.argv[4]=="rematch")
