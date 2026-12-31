"""F600. Stress the binary memory calculation on deranged larger sets."""
import json
from pathlib import Path
import sys
import time
import torch

from memory_fetch import digest
from memory_fingerprints import selector
from memory_reader import Reader,load,save
from memory_repair import verify_fit
from memory_day_scores import fixtures
from memory_panels import WIDTHS,panels,evaluate,winner
from memory_alternatives import refit,measure,compare_binary

SPEC = Path(__file__).resolve().parents[1]/"tasks/00588-memory-width.json"


def checks(results):
    items = []
    def record(group,metric,count,value):
        items.append(dict(group=group,metric=metric,count=count,value=value))
    all_cells = [x for d in results.values() for x in d.values()]
    n = sum(c["n"] for c in all_cells)
    record("literal","errors",n,0)
    for tag,key in (("known","familiar"),("new","new")):
        record("roles",key,len(WIDTHS),min(c["roles"] for c in results[tag].values()))
    record("reference","accuracy",n,sum(c["reference"] for c in all_cells)/n)
    record("position","accuracy",n,sum(c["position"] for c in all_cells)/n)
    record("names","accuracy",len(all_cells),min(c["oracle"]/c["n"] for c in all_cells))
    record("replay","errors",4096,0)
    compare_binary()
    assert winner([1.,1.,0.]) is None and winner([.1,.7,.2])==1
    record("fixture","errors",fixtures()+2,0)
    return items


def main(stage,model,folder,data):
    assert stage in ("pilot","run","verify")
    pilot = stage=="pilot"
    out = Path(folder)
    out.mkdir(exist_ok=True,parents=True)
    src = Path(data)/"exp_00599/001_repair"
    def archive(key,x):
        path = out/(key+".json")
        if stage=="verify":
            assert load(path)==json.loads(json.dumps(x,allow_nan=False)),key
        else:
            save(path,x)

    reader = Reader(model)
    m = selector(data)
    start = time.perf_counter()
    sources = {k:digest(src/(k+".json")) for k in ("fit","labels")}
    if pilot:
        verify_fit(reader,m,src)
        coeff = None
    else:
        pre = load(out/"preflight.json")
        assert pre["spec_sha256"]==digest(SPEC) and pre["sources"]==sources
        assert pre["gpu"]==reader.info["gpu"]
        coeff,elapsed = refit(reader,m,src)
        archive("coefficients",coeff)
    output = {}
    for tag in ("known","new"):
        output[tag] = {}
        for k in WIDTHS:
            rows = list(panels(k,tag=="new",pilot))
            status = measure(reader,m,rows,k,coeff)
            print(tag,k,status)
            if not pilot:
                archive(f"{tag}-{k}",rows)
                result = evaluate(rows,k)
                for arm,s in result["scores"].items():
                    print(arm,s.get("first"),s["answers"],s["groups"])
                status.update(result)
            output[tag][str(k)] = status
    assert all(not p.requires_grad and p.grad is None for p in reader.net.parameters())
    if pilot:
        evidence = checks(output)
        print(evidence)
        archive("preflight",dict(spec_sha256=digest(SPEC),sources=sources,
                                 observations=evidence,results=output,**reader.info))
    else:
        archive("results",output)
        if stage=="run":
            archive("time",dict(seconds=time.perf_counter()-start,refit=elapsed,
                                peak_bytes=torch.cuda.max_memory_allocated(),**reader.info))
    print("Finished",stage,"all sizes and both vocabularies")


if __name__=="__main__":
    main(*sys.argv[1:])
