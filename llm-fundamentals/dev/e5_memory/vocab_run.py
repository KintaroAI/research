"""F641. Compositional ownership questions after opening the lexical search space."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, load, save
from .campaign import verify
from .drift_cases import CELLS, ORIGINAL, grammar, validate
from .drift_path import controls, read, scores
from .drift_run import compare, decision
from .graph_score import paired
from .lexical_run import contrast
from .model import digest
from .read_path import assemble, configure
from .vocab_gate import kinds, sources


LABELS = ("Pool","Open")


def ask(reader,words,cell,rows,table,train):
    validate(rows,"test",cell)
    def pair(item):
        a,b = grammar(item["event"])
        return " ".join(sorted(ORIGINAL.get(x,x) for x in (a,b)))
    sample = paired([dict(article=pair(r)) for r in rows[::8]],range(128),seed=641)
    keep = ("Text","Empty","ReverseText","Raw0")+(("Byte0",) if "Byte" in kinds(cell) else ())
    for r in rows:
        for key in ("top","pred"):
            r[key] = {k:r[key][k] for k in keep}
    times,extra = {},{}
    for kind in kinds(cell):
        name = cell+"_"+kind
        for label in ("Soft","Pool","Open","Swap"):
            arm = kind+label
            if label=="Soft":
                x = torch.as_tensor(words[name+"Slots"],device="cuda")
                events = assemble(x,table,train)
            else:
                events = reader.embed(torch.as_tensor(words[name+label],device="cuda"))
            times[arm] = read(reader,rows,arm,events)
            controls(rows,arm)
            s = scores(rows,arm)
            print(cell,arm,"correct",s["rows"],"panels",s["panels"],flush=True)
        for label in LABELS:
            arm = kind+label
            extra[arm] = {a.lower():contrast(rows,arm,rows,kind+a,sample) for a in ("Soft","Swap")}
    return dict(rows=rows,scores={k:scores(rows,k) for k in rows[0]["pred"]},
                timing=times,pairs=compare(rows,times,seed=641),extra=extra)


def composition(cell,label):
    primary = "Raw"+label
    pairs = cell["pairs"][primary]
    controls = (pairs[primary+"Fixed"],pairs[primary+"Unrelated"],cell["extra"][primary]["swap"])
    return (cell["scores"][primary]["rows"]>=.70*1024 and
            2*pairs["Text"]["retained"]>=cell["scores"]["Text"]["panels"] and
            all(v["diff"]["ci95"][0]>0 for v in controls))


@torch.no_grad()
def run(prior,codes,books,incoming,moments,lexical,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    info = sources(prior,codes,books,incoming,moments,lexical)
    reader = Reader(qwen)
    require(reader.info==info==proof["reader"],"reader")
    for f,h in load(out/"roundtrip.json")["files"].items():
        require(digest(out/f)==h,("changed words",f))
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    train = np.load(prior/"train_ids.npy")
    reference = load(incoming/"test.json")["cells"]
    with np.load(out/"words.npz",allow_pickle=False) as words:
        cells = {c:ask(reader,words,c,reference[c]["rows"],table,train) for c in CELLS}
    decisions,cross = {},{}
    for label in LABELS:
        d = decision(cells,label)
        d["improved"] = all(m["diff"]["ci95"][0]>0 for m in
                            cells["new"]["extra"]["Raw"+label].values())
        decisions[label] = d
        cross[label] = {c:composition(cells[c],label) for c in ("names","verbs")}
    verify(out,spec)
    require(not (out/"test.json").exists(),"fresh run")
    save(out/"test.json",dict(cells=cells,decision=decisions,composition=cross,
                             peak_bytes=torch.cuda.max_memory_allocated()))
    print("F641",decisions,cross)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
