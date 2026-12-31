"""F596 training and replay. Build addresses without reader feedback."""
import sys
from pathlib import Path
import time
import torch

from memory_bridge import Interface,checksum
from memory_ground import Compact
from memory_reader import Reader,load,save
from memory_fetch import digest
from memory_conclusion import LEXICAL
from memory_objective_eval import restore
from memory_covariance import Train,fixtures,initialize,counting,WORDS,ORIGINAL,FORMS,METHODS,SEEDS
from memory_address import Questions,address,gains
import memory_metrics as mm

SPEC=Path(__file__).resolve().parents[1]/"tasks/00584-memory-covariance.json"
TICKS=(0,64,256,1024)


def pilot(io,out):
    reader=io.io.reader
    tr=Train(reader)
    starts={}
    for seed in SEEDS:
        for shuffled in (False,True):
            m,opt=initialize(seed)
            h=checksum(m)
            assert starts.setdefault(str(seed),h)==h
            batch=torch.arange(128,device="cuda")
            values=tr.update(m,opt,shuffled,batch)
            assert torch.isfinite(values).all() and values[1]>0 and checksum(m)!=h
            assert all(not p.requires_grad and p.grad is None for p in reader.net.parameters())
    known={x for v in ORIGINAL for x in v}
    fresh={x for v in WORDS for x in v}
    assert not known.intersection(fresh) and len(fresh)==40
    for word in sorted(fresh):
        for prefix in (""," "):
            reader.single(prefix+word)
    stats={}
    for form in FORMS:
        q=Questions(io,"pilot",form)
        stats[form]={k:q.text(k) for k in ("full","compact")}
    observations=[]
    def add(group,n,value=0,metric="errors"):
        observations.append(dict(group=group,count=n,value=value,metric=metric))
    add("oracle",256*4)
    add("vocab",40)
    add("matched",3)
    add("gradient",6)
    add("loss",fixtures())
    add("metric",mm.fixtures(q.rows[:8]))
    s=stats["base"]["compact"]
    add("known",256,s["rows"]/256,"accuracy")
    add("known",32,s["groups"]/32,"complete")
    pre=dict(observations=observations,spec_sha256=digest(SPEC),starts=starts,stats=stats,**reader.info)
    print(observations)
    save(out/"preflight.json",pre)


def fit(io,out,pre):
    tr=Train(io.io.reader)
    start=time.perf_counter()
    log={}
    q=Questions(io,"pilot","base")
    for seed in SEEDS:
        for shuf in (False,True):
            name=("shuffled" if shuf else "paired")+str(seed)
            m,opt=initialize(seed)
            assert checksum(m)==pre["starts"][str(seed)]
            rng=torch.Generator().manual_seed(seed)
            record={}
            for step in range(TICKS[-1]+1):
                if step:
                    batch=torch.randint(4096,(128,),generator=rng).cuda()
                    measures=tr.update(m,opt,shuf,batch)
                if step in TICKS:
                    with torch.no_grad():
                        _,r=q.encoded(m)
                    role={k:{t:w[t] for t in ("expected","reversed")} for k,w in r.items()}
                    record[step]=dict(role=role,terms=measures.tolist() if step else None)
                    print(name,step,[r[k]["expected"] for k in r])
            path=out/(name+".pt")
            assert not path.exists()
            torch.save(m.state_dict(),path)
            log[name]=dict(records=record,checkpoint=digest(path))
    assert all(p.grad is None for p in io.io.reader.net.parameters())
    save(out/"fit.json",dict(log=log,paired=counting(tr.paired),shuffled=counting(tr.shuffled),
                            seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated()))


def models(folder,data):
    trained=load(folder/"fit.json")
    for name,entry in trained["log"].items():
        model,_=initialize(int(name[-3:]))
        path=folder/(name+".pt")
        assert digest(path)==entry["checkpoint"]
        model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
        yield name,model.eval().requires_grad_(False)
    yield "counts",trained["paired"]
    yield "uncoupled",trained["shuffled"]
    p=data/"exp_00594/001_objective/lexical"
    assert digest(p/"weights.pt")==LEXICAL
    yield "lexical",restore(p).requires_grad_(False)


@torch.no_grad()
def evaluate(io,out,data,verify):
    then=time.perf_counter()
    def archive(k,v):
        p=out/(k+".json")
        if verify:
            assert load(p)==v,k
        else:
            save(p,v)
    forms={}
    roles={}
    search={}
    parameters=dict(models(out,data))
    assert tuple(parameters)==METHODS
    reference=load(data/"exp_00594/001_objective/lexical/rows-590.json")
    for form in FORMS:
        print(form)
        q=Questions(io,"test",form)
        s={key:q.text(key) for key in ("compact","full")}
        roles[form]={}
        for name,model in parameters.items():
            x,trace=q.encoded(model)
            roles[form][name]=trace
            s[name]=q.forecast(x,"forward",name)
            if form=="base":
                search[name],raw=address(q,model)
                archive("search-"+name,raw)
        if form!="unseen":
            for r,b in zip(q.rows,reference,strict=True):
                assert r["arms"]["lexical"]==b["arms"][form+".soft"]
        forms[form]=dict(scores=s,gain=gains(q.rows))
        archive("rows-"+form,q.rows)
    archive("results",dict(forms=forms,roles=roles,search=search))
    elapsed=time.perf_counter()-then
    if not verify:
        save(out/"time.json",dict(seconds=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),**io.io.reader.info))
    print("Verified" if verify else "Recorded",len(parameters),"writers on four panels",elapsed)


def main(stage,model,folder,data):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    reader=Reader(model)
    io=Compact(Interface(reader))
    if stage=="pilot":
        pilot(io,out)
        return
    pre=load(out/"preflight.json")
    assert digest(SPEC)==pre["spec_sha256"] and pre["gpu"]==reader.info["gpu"]
    if stage=="fit":
        fit(io,out,pre)
    else:
        assert stage in ("run","verify")
        evaluate(io,out,Path(data),stage=="verify")


if __name__=="__main__":
    main(*sys.argv[1:])
