"""F599. Follow a predicted name to its actual current schedule."""
from pathlib import Path
import sys
import time
import json
from tempfile import TemporaryDirectory

import torch

from memory_reader import Reader,save,load
from memory_fetch import digest
from memory_fingerprints import selector
from memory_route import first,fit,distill
from memory_days import calendars
from memory_readout import read
from memory_day_scores import fixtures,summarize,hit

SPEC = Path(__file__).resolve().parents[1]/"tasks/00587-memory-repair.json"


def qualification(reader,m,data):
    changes = [p._version for p in reader.net.parameters()]
    checks,results = [],{}
    def add(group,n,value=0,metric="errors"):
        checks.append(dict(group=group,count=n,value=value,metric=metric))
    for tag in ("known","new"):
        fresh = tag=="new"
        rows,a,b = first(reader,m,"pilot",fresh,data,None)
        events,cases,cost = calendars(rows,reader.single,fresh,True)
        assert len(cases)==1024 and len(events)==1280
        accuracy = sum(r["first"]["teacher"]==r["first"]["oracle"] for r in rows)/len(rows)
        results[tag] = dict(owner=accuracy,prompts={})
        for mode in ("city","day"):
            calls = read(reader,rows,events,cases,a,b,mode,True)
            hits = [hit(c["answers"]["oracle"],c["gold"]) for c in cases]
            groups = sum(all(hits[i:i+32]) for i in range(0,len(cases),32))
            results[tag]["prompts"][mode] = dict(rows=sum(hits),groups=groups,calls=calls)
        print(tag,results[tag])
    original = results["known"]
    scores = original["prompts"]
    style = max(scores,key=lambda k:(scores[k]["groups"],scores[k]["rows"],k=="city"))
    add("chronology",2048)
    add("prompts",2048)
    add("first",512)
    add("owner",256,original["owner"],"accuracy")
    add("oracle",1024,scores[style]["rows"]/1024,"accuracy")
    add("oracle",32,scores[style]["groups"]/32,"groups")
    add("metric",fixtures())
    torch.manual_seed(599)
    hops = torch.randn(8,2,2),torch.randn(8,2,2,2,2)
    fit(hops,torch.arange(8)%2,steps=4)
    assert all(not p.requires_grad and p.grad is None for p in reader.net.parameters())
    assert changes==[p._version for p in reader.net.parameters()]
    add("frozen",1)
    print(style,checks)
    return dict(style=style,observations=checks,results=results,spec_sha256=digest(SPEC),**reader.info)


def verify_fit(reader,m,out):
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp)
        distill(reader,m,fresh)
        assert load(out/"labels.json")==load(fresh/"labels.json")
        same = lambda p:{k:v for k,v in load(p/"fit.json").items() if not k.endswith("_seconds")}
        assert same(out)==same(fresh)
        print("All labels, six coefficients and three permuted runs replayed.")


def main(stage,model,folder,data):
    out = Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    data = Path(data)
    reader = Reader(model)
    m = selector(data)
    if stage=="pilot":
        return save(out/"preflight.json",qualification(reader,m,data))
    pre = load(out/"preflight.json")
    assert pre["gpu"]==reader.info["gpu"] and digest(SPEC)==pre["spec_sha256"]
    if stage=="fit":
        return distill(reader,m,out)
    assert stage in ("run","verify")
    if stage=="verify":
        verify_fit(reader,m,out)

    def archive(key,x):
        path = out/(key+".json")
        if stage=="verify":
            assert load(path)==json.loads(json.dumps(x,allow_nan=False)),key
        else:
            save(path,x)

    start = time.perf_counter()
    results = {}
    for tag in ("known","new"):
        fresh = tag=="new"
        coeff = load(out/"fit.json")["coefficients"]
        rows,a,b = first(reader,m,"test",fresh,data,coeff)
        events,cases,cost = calendars(rows,reader.single,fresh,False)
        assert len(cases)==4096 and len(events)==5120
        archive(tag+"-rows",rows)
        archive(tag+"-events",events)
        print(tag,"first hop replayed, beginning schedule readout")
        calls = read(reader,rows,events,cases,a,b,pre["style"],False)
        archive(tag+"-cases",cases)
        report = summarize(rows,cases)
        results[tag] = dict(report,style=pre["style"],cost=cost,calls=calls)
        for arm,s in report["scores"].items():
            print(arm,s["rows"],s["strict"],s["groups"],s["complete"],s["opposite"])
        print(report["tests"])
    archive("results",results)
    if stage=="run":
        archive("time",dict(seconds=time.perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),
                            **reader.info))
    print("Finished",stage,"both streams, all readings and scores")


if __name__=="__main__":
    main(*sys.argv[1:])
