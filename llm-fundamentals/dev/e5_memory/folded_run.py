"""F653. Check short-list dependence and compact fixed-bank scoring separately."""
from pathlib import Path
from shutil import copyfile
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import Reader

from .actors_run import ask,compare,pin,prompts
from .audit import load,require,save
from .campaign import Setup,verify
from .canonical_gate import PINS,bank
from .certify_gate import PREVIOUS,check_probes
from .certify_write import verify_scores
from .drift_cases import CELLS,ORIGINAL,grammar
from .drift_path import record,scores
from .folded import apply,build,check as numerical,fixtures
from .graph_score import paired
from .identity_select import predict,select
from .lexical_run import contrast
from .model import digest
from .moments import hidden
from .prefix_model import snapshot
from .read_fit import load_adapter
from .read_path import configure
from .vocab_gate import kinds

IDENTITY = "5a370b79a4c43c5f8e0e4618681dcddb02b64079a54d3004bf54d5ccb55eab2f"
ARMS = ("Open","Small")


def sources(prior,cert,identity,aliases,previous):
    require(digest(identity/"audit.json")==IDENTITY,"F651 audit")
    evidence = load(identity/"audit.json")
    require(evidence["passed"] and all(evidence["composition"].values()) and
            all(evidence["decision"].values()),"prior success")
    for root,files in ((identity,evidence["files"]),(aliases,PINS),(previous,PREVIOUS)):
        for f,h in files.items():
            require(digest(root/f)==h,("changed file",root,f))
    proof = load(identity/"qualification.json")
    require(pin(cert)==proof["reader"] and digest(prior/"adapter.pt")==proof["prior_sha256"],
            "F647 or original checkpoint")
    return proof


def cases(prior,incoming,identity,proof):
    scale = load(identity/"fit.json")["scale"]
    net = load_adapter(prior,"cpu")
    weights = np.load(identity/"Aligned.npy")
    with np.load(identity/"pool.npz") as data:
        ids,table = data["ids"],data["table"]
    with np.load(identity/"words.npz",allow_pickle=False) as earlier:
        for cell in CELLS:
            for kind in kinds(cell):
                key = cell+"_"+kind
                source = (incoming/(cell+"_byte.npz") if kind=="Byte" else
                          prior/"test.npy" if cell=="old" else incoming/(cell+"_test.npy"))
                require(digest(source)==proof["signals"][key],"changed E5 records")
                x = record(prior,incoming,cell,"test",kind=="Byte")
                h = hidden(net,x)
                design = np.column_stack((h[:,:-1],scale*x.astype(np.float64),h[:,-1]))
                vectors = predict(h,x,scale,weights)
                rows = earlier[key+"Pool"]
                require(np.array_equal(vectors,earlier[key+"Soft"]) and
                        np.array_equal(select(vectors,ids,table)[0],rows[:,[0,6]]),"F651 actor choices")
                yield cell,kind,key,design,vectors,rows


def qualify(reader,prior,incoming,identity,proof,out,spec,aliases,previous,qwen):
    out.mkdir(parents=True,exist_ok=True)
    require(not list(out.iterdir()),"new trial")
    gate = Setup(out,spec)
    checks = fixtures()
    require(all(checks.values()),"score fixtures")
    gate.passed("numeric","folded",1)
    for f in PINS:
        copyfile(aliases/f,out/f)
    v = bank(reader,qwen,aliases)
    with np.load(identity/"pool.npz") as data:
        pool = torch.as_tensor(data["ids"],device="cuda")
        require(np.array_equal(reader.embed(pool).float().cpu().numpy(),data["table"]),"pool embeddings")
    check_probes(reader,v,pool,out,previous,gate)
    original = load(identity/"test.json")["cells"]
    n = 0
    for cell,kind,key,_,_,rows in cases(prior,incoming,identity,proof):
        trial = prompts(cell)
        ask(reader,trial,"Base",rows)
        for suffix in ("","Fixed","Unrelated"):
            compare(trial,"Base"+suffix,original[cell],kind+"Pool"+suffix)
        n += 1
    for k,count in (("inputs",n),("slots",n*768),("ordinary",len(v.canonical)),("classes",len(v.ids))):
        gate.passed("prior",k,count)
    for a in ("answers","Fixed","Unrelated"):
        gate.passed("replay",a,n*1024)
    gate.finish([*PINS,"probe.json","certs.json"],identity_sha256=IDENTITY,reader=reader.info,
                fixtures=checks,classes=v.info)


def choose(reader,prior,incoming,identity,proof,aliases,qwen,out):
    require(not (out/"inputs.npz").exists(),"fresh selection")
    build(out,identity)
    v = bank(reader,qwen,aliases)
    inputs,ranks,report = {},{},{}
    for _,_,key,z,y,prior_choices in cases(prior,incoming,identity,proof):
        x = torch.as_tensor(y,device="cuda")
        torch.cuda.synchronize()
        t = perf_counter()
        idx,leading,near = v.search(x)
        torch.cuda.synchronize()
        t1 = perf_counter()
        full = verify_scores(reader,v,x,idx,leading,near)
        torch.cuda.synchronize()
        t2 = perf_counter()
        opened = idx[:,:,0].cpu().numpy()
        t3 = perf_counter()
        small,runner,gap = apply(out/"folded.npz",z)
        t4 = perf_counter()
        test = numerical(out/"folded.npz",z,identity)
        require(test["within_bound"]==test["comparisons"]==62208 and test["slots"]==768,"folding bound")
        for name,choices in (("Open",opened),("Small",small)):
            rows = prior_choices.copy()
            rows[:,[0,6]] = choices
            inputs[key+name] = rows
        ranks.update({key+"IDs":idx.cpu().numpy(),key+"Scores":leading.cpu().numpy(),
                      key+"Near":near.cpu().numpy(),key+"Runner":runner,key+"Margin":gap})
        report[key] = dict(full=full,compact=test,search_seconds=t1-t,check_seconds=t2-t1,
                           cpu_seconds=t4-t3,changed={a:int((inputs[key+a]!=prior_choices).sum())
                                                       for a in ARMS})
        print(key,report[key]["changed"],"margins",full["min_gap"],test["minimum_margin"],flush=True)
    np.savez(out/"inputs.npz",**inputs)
    np.savez(out/"ranks.npz",**ranks)
    files = {k:digest(out/k) for k in ("inputs.npz","ranks.npz","qualification.json","folded.npz",
                                       "folded.json")}
    save(out/"selection.json",dict(files=files,banks=report,classes=v.info,
                                   peak_bytes=torch.cuda.max_memory_allocated()))


def evaluate(reader,identity,out):
    for f,h in load(out/"selection.json")["files"].items():
        require(digest(out/f)==h,("selection drift",f))
    base = load(identity/"test.json")["cells"]
    cells = {}
    passes = {a:True for a in ARMS}
    def pair(r):
        return " ".join(sorted(ORIGINAL.get(x,x) for x in grammar(r["event"])))
    with np.load(out/"inputs.npz") as bank,np.load(identity/"words.npz") as original:
        for c in CELLS:
            rows = prompts(c)
            ref = base[c]["rows"]
            for row,r in zip(rows,ref,strict=True):
                for k in ("pred","top"):
                    row[k]["Text"] = r[k]["Text"]
            sample = paired([dict(article=pair(r)) for r in rows[::8]],range(128),seed=653)
            timing,effects = {},{}
            for kind in kinds(c):
                prior = kind+"Pool"
                for m in ARMS:
                    arm = kind+m
                    words = bank[c+"_"+arm]
                    timing[arm] = ask(reader,rows,arm,words)
                    same = np.array_equal(words,original[c+"_"+prior])
                    exact = all(r[k][arm]==s[k][prior] for r,s in zip(rows,ref,strict=True)
                                for k in ("pred","top"))
                    passes[m] &= same and exact
                    effects[arm] = contrast(rows,arm,ref,prior,sample)
            cells[c] = dict(rows=rows,timing=timing,contrasts=effects,
                            scores={a:scores(rows,a) for a in rows[0]["pred"]})
    save(out/"test.json",dict(cells=cells,passed=passes,peak_bytes=torch.cuda.max_memory_allocated()))
    print(passes)


@torch.no_grad()
def run(mode,prior,incoming,cert,identity,qwen,out,spec,aliases,previous):
    configure()
    proof = sources(prior,cert,identity,aliases,previous)
    if mode!="check":
        gate = verify(out,spec)
        require(gate["identity_sha256"]==IDENTITY and gate["reader"]==proof["reader"],"gate")
    reader = Reader(qwen)
    state = snapshot(reader)
    require(reader.info==proof["reader"] and not reader.net.training,"frozen reader")
    if mode=="check":
        qualify(reader,prior,incoming,identity,proof,out,spec,aliases,previous,qwen)
    elif mode=="select":
        choose(reader,prior,incoming,identity,proof,aliases,qwen,out)
    else:
        require(mode=="test" and not (out/"test.json").exists(),"new test")
        evaluate(reader,identity,out)
    require(state==snapshot(reader),"frozen weights changed")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
