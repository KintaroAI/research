"""F601. Score six A clauses, then six B clauses for just the leading A."""
from pathlib import Path
import sys
import time
import json

import torch
from torch.nn import functional as F

from memory_fingerprints import selector
from memory_reader import Reader,save,load
from memory_fetch import digest
from memory_pool import weight,pool
from memory_alternatives import format_words
from memory_route import Values,prompts
from memory_covariance import ORIGINAL,WORDS
from memory_missing import (cases,reference,classify,score,fit_threshold,fixtures,
                            WIDTH,METHODS)

SPEC = Path(__file__).resolve().parents[1]/"tasks/00589-memory-insufficient.json"


def phrases(rows,side):
    if side=="x":
        return [" ".join(f"The {o} lies in the {c} box." for c,o in r["x"]) for r in rows]
    return [" ".join(f"The {c} box is with {n}." for c,n in r["y"]) for r in rows]


def normalize(x):
    return F.normalize(x.float(),dim=-1)


def encode(writer,text):
    indices = writer.v.encode(text)
    prob = weight(writer.logits,indices)
    values = writer.v.values
    original = pool(values,indices,prob).bfloat16().reshape(len(text),WIDTH,2,-1)
    words = values[1,indices].float()
    uniform = (prob@words).bfloat16()
    mask = (indices>=0).float()
    mean = ((mask/mask.sum(-1,keepdim=True)).unsqueeze(2)@words).bfloat16()
    highest = indices.gather(-1,prob.argmax(-1))
    ids = writer.spaced[highest].reshape(len(text),-1)
    return dict(original=original,spaced=uniform,mean=mean),ids


def route(q,a,b,dictionary,full):
    # Summing normalized vectors gives exactly the cosine sum used at
    # equal weights in F600. No full clause-by-clause attention at test.
    u,v = [normalize(t).sum(2) for t in (a,b)]
    first = (q[:,None,:]*u).sum(-1)
    win = first.argmax(1)
    batch = torch.arange(len(q),device=q.device)
    second = (u[batch,win][:,None,:]*v).sum(-1)
    if full:
        matrix = u@v.transpose(-1,-2)
        assert torch.allclose(second,matrix[batch,win],atol=1e-5,rtol=1e-5)
        assert torch.equal(second.argmax(1),matrix[batch,win].argmax(1))
    assert first.shape==second.shape==(len(q),WIDTH)
    lookup = normalize(b[:,:,-1])@dictionary.T
    assert torch.isfinite(lookup).all() and torch.isfinite(first).all() and torch.isfinite(second).all()
    return first.tolist(),second.tolist(),lookup.argmax(-1).tolist()


@torch.no_grad()
def predict(reader,m,rows,pilot):
    writer = Values(reader,m)
    names = ORIGINAL[1]+WORDS[1]
    dictionary = normalize(reader.embed(reader.tokens([" "+n for n in names])).squeeze(1))
    for start in range(0,len(rows),64):
        part = rows[start:start+64]
        a,x = encode(writer,phrases(part,"x"))
        b,y = encode(writer,phrases(part,"y"))
        for r,u,v in zip(part,format_words(reader,x),format_words(reader,y),strict=True):
            r["u"],r["v"] = u,v
        q = normalize(prompts(reader,part).squeeze(1))
        for method in METHODS:
            first,second,words = route(q,a[method],b[method],dictionary,pilot)
            for r,f,s,w in zip(part,first,second,words,strict=True):
                r["raw"][method] = dict(a=f,b=s,names=[names[j] for j in w])


def calibrate(reader,m):
    sets = {}
    for tag in ("known","new"):
        rows = list(cases(tag=="new",True))
        predict(reader,m,rows,True)
        sets[tag] = rows
    thresholds = {k:[fit_threshold(sets["known"],k,t) for t in "ab"] for k in METHODS}
    print("frozen thresholds",thresholds)
    results = {}
    for tag,rows in sets.items():
        classify(rows,thresholds)
        results[tag] = score(rows)
    minimum = min(reference(rows) for rows in sets.values())
    accuracy = min(sum(result["scores"]["original_forced"]["correct"][:2])/64
                   for result in results.values())
    checks = [dict(group=g,metric=field,count=n,value=v) for g,field,n,v in [
        ("reference","accuracy",384,1),("coverage","minimum",12,minimum),
        ("decode","accuracy",128,accuracy),("shortcut","hits",128,0),
        ("linear","errors",384,0),("fixtures","errors",fixtures(),0)]]
    print(checks)
    return dict(results=results,thresholds=thresholds,observations=checks,
                spec_sha256=digest(SPEC),**reader.info),sets


def main(stage,model,folder,data):
    out = Path(folder)
    out.mkdir(exist_ok=True,parents=True)
    reader = Reader(model)
    m = selector(data)
    def record(name,obj):
        dest = out/(name+".json")
        if stage=="verify":
            assert load(dest)==json.loads(json.dumps(obj,allow_nan=False)),name
        else:
            save(dest,obj)
    if stage=="pilot":
        pre,sets = calibrate(reader,m)
        record("pilot-rows",sets)
        record("preflight",pre)
        return
    pre = load(out/"preflight.json")
    assert digest(SPEC)==pre["spec_sha256"] and pre["gpu"]==reader.info["gpu"]
    assert stage in ("run","verify")
    if stage=="verify":
        checked,sets = calibrate(reader,m)
        record("pilot-rows",sets)
        record("preflight",checked)
    results = {}
    start = time.perf_counter()
    for tag in ("known","new"):
        rows = list(cases(tag=="new",False))
        predict(reader,m,rows,False)
        classify(rows,pre["thresholds"])
        assert reference(rows)==256
        results[tag] = score(rows)
        for key,counts in results[tag]["scores"].items():
            print(tag,key,counts)
        record(tag,rows)
    record("results",results)
    if stage=="run":
        record("time",dict(seconds=time.perf_counter()-start,
                           peak_bytes=torch.cuda.max_memory_allocated(),**reader.info))
    print("Finished",stage,"both vocabularies")


if __name__=="__main__":
    if sys.argv[1]=="test":
        print("Passed",fixtures(),"fixtures")
    else:
        main(*sys.argv[1:])
