"""F629. Change the later pronoun to the generated token and pin all other inputs."""
from pathlib import Path
import sys
import torch

from memory_reader import Reader
from .audit import load, save, require
from .bridge_path import evaluate
from .bridge_run import PRIOR, prior_inputs, original
from .bridge_score import fixtures, report
from .campaign import Setup, verify
from .explicit import Explicit
from .model import digest
from .read_eval import recall
from .read_fit import load_adapter
from .read_path import configure

PRONOUN = "4e74b23e4a402d7f903109fe93c85f66a8960fcac1da12e59e2ec33d22635290"


def prior_controls(prev):
    file = prev/"pilot.json"
    require(digest(file)==PRONOUN,"F628 pilot changed")
    old = load(file)
    require(report(old["rows"],old["timing"])==old and not old["qualified"]
            and old["scores"]["Text"]["final"]==298,"F628 recount")
    return old["rows"]


def check(reader,prior,prev,out,spec,first,cue):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh results")
    gate = Setup(out,spec)
    old = prior_controls(prev)
    gate.passed("closures","panels",fixtures())
    require(len(first["test"])==1024,"owner archive")
    gate.passed("archive","main",len(first["test"]))
    data = evaluate(reader,first["pilot"],"pilot",original(reader,prior,"pilot"),copy_cue=cue)
    save(out/"pilot.json",data)
    save(out/"vocabulary.json",cue.bank)
    rows = data["rows"]
    require(len(rows)==len(old)==512,"pilot size")
    keys = ("address","emitted","first","person","suffix","gold","event")
    require(all(r[k]==ref[k] for r,ref in zip(rows,old) for k in keys),"new observations")
    gate.passed("pilot","prior",len(rows))
    gate.passed("grammar","pilot",len(rows))
    gate.passed("exact","pilot",len(rows))
    for arm,label in zip(("Text","Empty","TextOpposite"),("text","empty","opposite")):
        altered = [dict(suffix=r["suffix"],gold="none",person="none",emitted=r["emitted"]) for r in rows]
        cue(reader,altered,arm)
        require(all(a["question"][arm]==r["question"][arm] and a["cue"][arm]==r["cue"][arm]
                    for a,r in zip(altered,rows)),"gold-dependent insertion")
        gate.passed("only_token",label,len(altered))
    flags = data["gates"]
    for name,success in (("text",all(flags[k] for k in ("accuracy","groups","panels","swaps"))),
                         ("empty",flags["empty"]),("opposite",flags["exchange"])):
        gate.rows.append(dict(metric="city",group=name,count=len(rows),value=int(success)))
    gate.finish(("pilot.json","vocabulary.json"),prior=PRIOR,previous=PRONOUN,reader=reader.info)


def run(mode,qwen,prior,prev,out,spec):
    proof = prior_inputs(prior)
    if mode!="check":
        evidence = verify(out,spec)
        require(evidence["prior"]==PRIOR and evidence["previous"]==digest(prev/"pilot.json"),
                "prior results changed")
        if mode=="verify":
            return
    configure()
    reader = Reader(qwen)
    require(reader.info==proof["reader"],"reader changed")
    first = {s:load(prior/(s+".json"))["owner"]["rows"] for s in ("pilot","test")}
    cue = Explicit(reader,first)
    if mode=="check":
        check(reader,prior,prev,out,spec,first,cue)
        return
    path = out/"test.json"
    require(mode in ("run","replay") and (mode=="replay")==path.exists(),"new run or replay")
    require(load(out/"vocabulary.json")==cue.bank,"token mapping changed")
    soft,_,_ = recall(prior,load_adapter(prior,"cuda"),"test")
    data = evaluate(reader,first["test"],"test",original(reader,prior,"test"),soft,cue)
    print("decision",data["qualified"],data["passed"],data["pairs"],flush=True)
    if mode=="run":
        save(path,data)
        save(out/"cost.json",dict(peak_bytes=torch.cuda.max_memory_allocated(),sha256=digest(path)))
    else:
        saved = load(path)
        require(digest(path)==load(out/"cost.json")["sha256"] and saved.keys()==data.keys()
                and all(saved[k]==data[k] for k in data if k!="timing"),"replay disagreement")
        save(out/"replay.json",dict(sha256=digest(path),timing=data["timing"],
                                    peak_bytes=torch.cuda.max_memory_allocated()))
        print("ID, token, question, rank, logits and decision replay exact.")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
