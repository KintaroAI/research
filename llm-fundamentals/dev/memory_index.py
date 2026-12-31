"""F597. Run or replay the two chronological streams, then save every returned time."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from memory_fetch import digest
from memory_reader import Reader,load,save
from memory_fingerprints import Encoder,selector,geometry
from memory_history import Catalog,MAX,METHODS,FORMS,run_index,validate,revision_fixture

SPEC=Path(__file__).resolve().parents[1]/"tasks/00585-memory-index.json"


def read_keys(path):
    keys=load(path)
    return {m:[[tuple(v) if isinstance(v,list) else v for v in a] for a in t] for m,t in keys.items()}


def evaluate(reader,model,out,tag,pilot,verify):
    catalog=Catalog(tag=="new")
    ops=catalog.stream(512 if pilot else MAX,pilot)
    encoder=Encoder(reader,model,catalog)
    keys,clock=encoder.prepare(catalog,ops,pilot)
    result=dict(geometry=geometry(keys,catalog.available),methods={})
    traces=dict(ops=ops)
    for k in METHODS:
        trace,stats,seconds=run_index(ops,keys[k])
        validate(ops,keys[k],trace)
        traces[k]=trace
        clock[k]=seconds
        result["methods"][k]=stats
        s=list(stats.values())[-1]
        print(tag,k,"right",s["right"],"miss",s["miss"],"false",s["false"],"read",s["read"],seconds)
    if not pilot:
        kp=out/(tag+"-keys.json")
        path=out/(tag+".npz")
        if verify:
            assert keys==read_keys(kp)
            with np.load(path,allow_pickle=False) as archive:
                for k,x in traces.items():
                    assert np.array_equal(archive[k],x),k
        else:
            assert not path.exists()
            save(kp,keys)
            np.savez_compressed(path,**traces)
    return result,clock


@torch.no_grad()
def main(stage,path,folder,data):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    pilot=stage=="pilot"
    verify=stage=="verify"
    assert pilot or verify or stage=="run"
    reader=Reader(path)
    model=selector(data)
    if not pilot:
        setup=load(out/"preflight.json")
        assert setup["gpu"]==reader.info["gpu"] and setup["spec_sha256"]==digest(SPEC)
    start=time.perf_counter()
    results={}
    costs={}
    for tag in ("known","new"):
        results[tag],costs[tag]=evaluate(reader,model,out,tag,pilot,verify)
    if pilot:
        checks=[]
        def add(group,n,value=0,metric="errors"):
            checks.append(dict(group=group,count=n,value=value,metric=metric))
        stats=[s["methods"] for s in results.values()]
        add("render",min(c["forms"] for c in costs.values()))
        add("batch",min(c["queries_and_writes"] for c in costs.values()))
        add("literal",512,sum(256-v["literal"]["512"]["right"]+v["literal"]["512"]["false"] for v in stats))
        add("bag",256,max(v["bag"]["512"]["right"]/256 for v in stats),"accuracy")
        add("tree",1024)
        add("revisions",revision_fixture())
        print(checks)
        save(out/"preflight.json",dict(observations=checks,spec_sha256=digest(SPEC),
                                      results=results,**reader.info))
    elif verify:
        assert results==load(out/"results.json")
        print("Replayed every address, cutoff, answer, visit count and aggregate.")
    else:
        save(out/"results.json",results)
        save(out/"time.json",dict(seconds=time.perf_counter()-start,costs=costs,
                                  peak_bytes=torch.cuda.max_memory_allocated(),**reader.info))


if __name__=="__main__":
    main(*sys.argv[1:])
