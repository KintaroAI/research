"""F628. Qualify and replay the two-turn chain on the same frozen reader."""
from pathlib import Path
import sys

import numpy as np
import torch

from memory_reader import Reader
from .audit import load, save, require
from .bridge_path import evaluate
from .bridge_score import fixtures
from .campaign import Setup, verify
from .model import digest
from .read_eval import recall
from .read_fit import load_adapter
from .read_path import configure

PRIOR = dict(pilot="0894325bbcd8cf1ce8b2e781724a667082685103acec7b62cb1182f5287c23b0",
             test="e3a298245b93e437362bab2f8d33794071fd8a7f2e6dabd4ed7764b29ac2033e",
             qualification="2680ee5044da753f2bc53269f95ba61527947fb0131588cb5f922548ba3a3e75",
             fit="915dbcc343db1c4dfc12e0217b5e0ad9ce95c4807e9470e2df2eaedebdef4faa")


def prior_inputs(prior):
    for key,h in PRIOR.items():
        require(digest(prior/(key+".json"))==h,("prior",key))
    proof = load(prior/"qualification.json")
    require(proof["tasks"]==["owner"],"pilot eligibility")
    for f,h in proof["files"].items():
        require(digest(prior/f)==h,("archive",f))
    require(digest(prior/"adapter.pt")==load(prior/"fit.json")["sha256"],"adapter")
    return proof


def original(reader,prior,split):
    ids = np.load(prior/(split+"_ids.npy"))
    return reader.embed(torch.as_tensor(ids,device="cuda"))


def check(reader,prior,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh results")
    gate = Setup(out,spec)
    gate.passed("closures","panels",fixtures())
    for split,n in (("pilot",128),("test",1024)):
        owner = load(prior/(split+".json"))["owner"]
        require(len(owner["rows"])==n and owner["qualified"],"prior ownership")
        gate.passed("archive",split,n)
    owner = load(prior/"pilot.json")["owner"]["rows"]
    data = evaluate(reader,owner,"pilot",original(reader,prior,"pilot"))
    save(out/"pilot.json",data)
    for metric,group in (("mapping","city"),("one_context","city"),("grammar","pilot"),
                         ("exact","pilot")):
        gate.passed(metric,group,len(data["rows"]))
    require(data["qualified"],("original failed",data["gates"]))
    for name in ("text","empty","opposite"):
        gate.passed("city",name,512)
    gate.finish(("pilot.json",),prior=PRIOR,reader=reader.info)


def run(mode, qwen, prior, out, spec):
    proof = prior_inputs(prior)
    if mode!="check":
        require(verify(out,spec)["prior"]==PRIOR,"setup drift")
        if mode=="verify":
            return
    configure()
    reader = Reader(qwen)
    require(reader.info==proof["reader"],"reader changed")
    if mode=="check":
        check(reader,prior,out,spec)
        return
    result = out/"test.json"
    require(mode in ("run","replay") and (mode=="replay")==result.exists(),"mode")
    soft,_,_ = recall(prior,load_adapter(prior,"cuda"),"test")
    owner = load(prior/"test.json")["owner"]["rows"]
    data = evaluate(reader,owner,"test",original(reader,prior,"test"),soft)
    print("decision",data["qualified"],data["passed"],data["pairs"],flush=True)
    if mode=="run":
        save(result,data)
        save(out/"cost.json",dict(peak_bytes=torch.cuda.max_memory_allocated(),sha256=digest(result)))
    else:
        saved = load(result)
        require(digest(result)==load(out/"cost.json")["sha256"] and saved.keys()==data.keys()
                and all(saved[k]==data[k] for k in data if k!="timing"),"changed outputs")
        save(out/"replay.json",dict(sha256=digest(result),timing=data["timing"],
                                    peak_bytes=torch.cuda.max_memory_allocated()))
        print("Exact second turn, IDs, scores, addresses and paired intervals replayed.")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
