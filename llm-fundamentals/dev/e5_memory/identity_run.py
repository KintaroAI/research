"""F651. Run Qwen only after the actor readouts and all words are fixed."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .actors_run import pin
from .audit import require,load,save
from .campaign import verify
from .drift_cases import CELLS,ORIGINAL,grammar,validate
from .drift_path import read,controls,scores
from .drift_run import compare,decision
from .graph_score import paired
from .lexical_run import contrast
from .model import digest
from .prefix_model import snapshot
from .read_path import configure
from .vocab_gate import kinds
from .vocab_run import composition

METHODS = ("Pool","Deranged","Reversed","Swap","Soft")


def ask(reader,words,prior_words,cell,reference,truth):
    def pair(item):
        a,b = grammar(item["event"])
        return " ".join(sorted(ORIGINAL.get(x,x) for x in (a,b)))
    rows = deepcopy(reference)
    validate(rows,"test",cell)
    sample = paired([dict(article=pair(r)) for r in rows[::8]],range(128),seed=651)
    keep = ("Text","Empty","ReverseText","Raw0")+(("Byte0",) if "Byte" in kinds(cell) else ())
    for r in rows:
        for key in ("top","pred"):
            r[key] = {k:r[key][k] for k in keep}
    timing,extra,actors = {},{},{}
    def count(ids):
        return int((ids[:,[0,6]]==truth[:,[0,6]]).all(1).sum())
    for kind in kinds(cell):
        name = cell+"_"+kind
        actors[kind+"Prior"] = count(prior_words[name+"Pool"])
        for m in METHODS:
            a = kind+m
            data = words[name+m]
            if m=="Soft":
                inputs = reader.embed(torch.as_tensor(words[name+"Pool"],device="cuda")).clone()
                require(inputs.dtype==torch.bfloat16,"BF16 reader")
                inputs[:,[0,6]] = torch.as_tensor(data,device="cuda",dtype=inputs.dtype)
            else:
                inputs = reader.embed(torch.as_tensor(data,device="cuda"))
                actors[a] = count(data)
            timing[a] = read(reader,rows,a,inputs)
            controls(rows,a)
        ref = kind+"Pool"
        extra[ref] = {m.lower():contrast(rows,ref,rows,kind+m,sample) for m in METHODS[1:]}
        extra[ref]["prior"] = contrast(rows,ref,reference,ref,sample)
    report = {a:scores(rows,a) for a in rows[0]["pred"]}
    print(cell,"both names",actors,"panels",{a:report[a]["panels"] for a in timing},flush=True)
    return dict(rows=rows,scores=report,timing=timing,pairs=compare(rows,timing,seed=651),
                extra=extra,actors=actors)


def decide(cells):
    primary = cells["names"]
    counts = primary["actors"]
    require(counts["RawPrior"]==215,"F647 actor counts")
    cross = {c:composition(cells[c],"Pool") for c in ("names","verbs")}
    passed = (counts["RawPool"]>counts["RawPrior"] and cross["names"] and
              all(primary["extra"]["RawPool"][k]["diff"]["ci95"][0]>0
                  for k in ("prior","deranged","reversed")))
    return dict(decision=decision(cells,"Pool"),composition=cross,passed=passed)


@torch.no_grad()
def run(prior,incoming,cert,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    require(not (out/"test.json").exists(),"fresh evaluation")
    for manifest in ("selection.json","fit.json"):
        for f,h in load(out/manifest)["files"].items():
            require(digest(out/f)==h,("input changed",f))
    reader = Reader(qwen)
    state = snapshot(reader)
    require(reader.info==pin(cert)==proof["reader"],"Qwen")
    reference = load(cert/"test.json")["cells"]
    cells = {}
    with np.load(out/"words.npz") as choices,np.load(cert/"words.npz") as old:
        for cell in CELLS:
            truth = np.load(prior/"test_ids.npy" if cell=="old" else incoming/(cell+"_test_ids.npy"))
            cells[cell] = ask(reader,choices,old,cell,reference[cell]["rows"],truth)
    require(state==snapshot(reader),"reader changed")
    result = decide(cells)
    save(out/"test.json",dict(cells=cells,peak_bytes=torch.cuda.max_memory_allocated(),**result))
    print("F651",result,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
