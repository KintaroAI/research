"""Test contextual prefixes only after fitting. No role decisions enter training."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from memory_reader import Reader,START,END
from .audit import load, save, require
from .bridge_run import prior_inputs
from .campaign import verify
from .model import digest
from .prefix_fit import initial_hash
from .prefix_model import (axes,compose,configure,direction_sign,fresh,objective,
                           order,states)
from .read_cases import events,grammar,queries,unique,validate
from .read_scores import measures,values
from .read_path import answer

MODELS = ("intact","damaged","start")
CONTROLS = ("damaged","intact_Fixed","intact_Unrelated")
BASE = ("Text","Soft","Empty")
POINTERS = {"Reverse":"Reverse","Fixed":"Fixed","Unrelated":"Unrelated"}


def metrics(rows):
    scores = {}
    for k in rows[0]["pred"]:
        scores[k] = measures(rows,"owner",k)
        scores[k]["role_by_verb"] = values(rows,"owner",k)[0].reshape(128,2,2,2).sum((0,1)).T.tolist()
    panels = {k:values(rows,"owner",k)[1] for k in scores}
    groups = defaultdict(list)
    for j,r in enumerate(rows[::8]):
        groups[tuple(sorted(grammar(r["event"])))].append(j)
    require(len(groups)==24,"name pair isolation")
    sample = np.random.default_rng(630).integers(0,len(groups),(20000,len(groups)))
    pairs = {}
    for k in ("Text","Soft","start",*CONTROLS):
        difference = panels["intact"].astype(int)-panels[k].astype(int)
        table = np.array([(len(ix),difference[ix].sum()) for ix in groups.values()])
        n,net = table[sample].sum(1).T
        pairs[k] = dict(gained=int((difference>0).sum()),lost=int((difference<0).sum()),
                        retained=int((panels["intact"]&panels[k]).sum()),
                        ci95_pp=np.quantile(100*net/n,[.025,.975]).tolist())
    passed = (scores["intact"]["rows"]>=.7*len(rows) and
              pairs["Text"]["retained"]*2>=scores["Text"]["panels"] and
              all(pairs[c]["ci95_pp"][0]>0 for c in CONTROLS))
    return dict(scores=scores,passed=passed,pairs=pairs)


def reference(prior):
    rows = list(queries("test","owner"))
    validate(rows,"test","owner")
    owner = load(prior/"test.json")["owner"]["rows"]
    for r,o in zip(rows,owner,strict=True):
        require(all(r[k]==o[k] for k in r),"reference")
        for column in ("top","pred"):
            r[column] = {a:o[column][a] for a in BASE}
    return rows


def questions(reader,rows,records,model):
    # Fetch the prefix by record address. The question follows the same four
    # learned positions regardless of how the event will be interrogated.
    first = reader.embed(reader.tokens([START]).expand(len(rows),-1))
    last = reader.embed(reader.tokens([r["suffix"]+END for r in rows]))
    copies = [dict(address={model:r["address"]["Soft"]}) for r in rows]
    timing = answer(reader,copies,model,first,last,records)
    require(timing["positions"]==29,"prefix length")
    answers = {}
    for r,out in zip(rows,copies):
        key = r["address"]["Soft"],r["suffix"]
        pair = (out["pred"][model],out["top"][model])
        require(answers.setdefault(key,pair)==pair,"duplicate output drift")
        r["pred"][model],r["top"][model] = pair
    require(len(answers)==768,"request grid")
    # All three controls are exact requests in this grid. Change only the address.
    for r in rows:
        for suffix,field in POINTERS.items():
            key = model+"_"+suffix
            r["pred"][key],r["top"][key] = answers[r["address"][field],r["suffix"]]
    return timing


def heldout(reader,prior):
    sentences = unique(events("test"))
    require(sentences==load(prior/"test_events.json"),"archive order")
    x = torch.as_tensor(np.load(prior/"test.npy"),device="cuda")
    ids = torch.as_tensor(np.load(prior/"test_ids.npy"),device="cuda")
    require(len(sentences)==384 and all(grammar(s)==grammar(sentences[i^2])[::-1]
                                        for i,s in enumerate(sentences)),"direction pairs")
    inputs = torch.cat([reader.tokens([START]).expand(len(x),-1),ids],1)
    teacher = torch.cat([states(reader,t,True) for t in inputs.split(32)])
    return x,teacher


def diagnose(reader,slots,teacher,scale,table):
    ids = order(np.arange(len(slots)//4))
    prefix = compose(reader,slots)
    actual = torch.cat([states(reader,b) for b in prefix.split(32)])[ids]
    target = teacher[ids]
    total,center,signed = objective(actual,target,scale)
    signs = direction_sign(actual,target,scale)
    d = axes(actual)[1]
    nearest = (normalize(slots,dim=-1)@normalize(table,dim=-1).T).amax(-1)
    norms = slots.norm(dim=-1)
    require(torch.isfinite(actual).all().item() and torch.isfinite(total).item(),"student states")
    return dict(n=len(slots),loss=total.item(),center=center.item(),direction=signed.item(),
                by_verb=(signs>0).sum(0).tolist(),energy=(d.square().mean((0,2))/scale[1]).tolist(),
                nearest_cosine=nearest.mean(0).tolist(),min_norm=norms.min().item(),
                max_norm=norms.max().item(),unique=int(torch.unique(slots.flatten(1),dim=0).shape[0]))


@torch.no_grad()
def compare(qwen,prior,out,spec):
    proof = verify(out,spec)
    prior_inputs(prior)
    configure()
    fit = load(out/"fit.json")
    require(fit["spec_sha256"]==proof["spec_sha256"] and fit["train"]==proof["train"],"fit")
    scale = torch.as_tensor(np.load(out/"scale.npy"),device="cuda")
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    reader = Reader(qwen)
    require(reader.info==proof["reader"],"reader changed")
    rows = reference(prior)
    x,teacher = heldout(reader,prior)
    diagnostics,timing = {},{}
    for model in MODELS:
        net = fresh(prior).eval()
        require(initial_hash(net)==fit["intact"]["initial_sha256"],"start checkpoint")
        if model!="start":
            require(digest(out/(model+".pt"))==fit[model]["sha256"],"fit changed")
            net.load_state_dict(torch.load(out/(model+".pt"),map_location="cpu",weights_only=True))
        torch.cuda.synchronize()
        start = time.perf_counter()
        slots = net(x)
        records = compose(reader,slots)[:,3:].contiguous()
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        timing[model] = questions(reader,rows,records,model)
        timing[model]["encode"] = elapsed
        diagnostics[model] = diagnose(reader,slots,teacher,scale,table)
        print(model,measures(rows,"owner",model),diagnostics[model],flush=True)
    return dict(rows=rows,diagnostics=diagnostics,timing=timing,**metrics(rows))


def run(mode,qwen,prior,out,spec):
    path = out/"test.json"
    require(mode in ("run","replay") and (mode=="replay")==path.exists(),"mode")
    data = compare(qwen,prior,out,spec)
    print("decision",data["passed"],data["pairs"],flush=True)
    if mode=="run":
        save(path,data)
        save(out/"cost.json",dict(peak_bytes=torch.cuda.max_memory_allocated(),sha256=digest(path)))
    else:
        saved = load(path)
        require(digest(path)==load(out/"cost.json")["sha256"] and saved.keys()==data.keys()
                and all(saved[k]==data[k] for k in data if k!="timing"),"prefix replay")
        save(out/"replay.json",dict(sha256=digest(path),timing=data["timing"],
                                    peak_bytes=torch.cuda.max_memory_allocated()))
        print("Verified scores, panel sensitivities and contextual diagnostics after reload.")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
