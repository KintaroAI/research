"""F638. Evaluate prewritten words in a frozen reader with matched controls."""
from pathlib import Path
import sys
import numpy as np
import torch
from memory_reader import Reader
from .audit import require, load, save
from .campaign import verify
from .drift_path import read, controls, scores
from .drift_run import compare, decision
from .graph_score import paired
from .lexical_gate import sources, LABELS, KINDS, CELLS
from .read_cases import grammar
from .read_path import configure
from .read_scores import values


def contrast(rows,arm,other,baseline,sample):
    _,hit = values(rows,"owner",arm)
    _,base = values(other,"owner",baseline)
    return dict(retained=int((hit&base).sum()),lost=int((~hit&base).sum()),
                gained=int((hit&~base).sum()),diff=sample(hit.astype(int)-base))


def extra(rows,reference,sample):
    answer = {}
    for kind in KINDS:
        for label in LABELS:
            arm = kind+label
            baseline = kind+(label[4:] if label.startswith("Slot") else "Full")
            answer[arm] = dict(soft=contrast(rows,arm,reference,baseline,sample),
                               swap=contrast(rows,arm,rows,kind+"SwapFull",sample))
    return answer


def ask(reader,words,cell,reference,sample):
    rows = reference["rows"]
    keep = ("Text","Empty","ReverseText","Raw0","Byte0")
    untouched = [dict(r) for r in rows]
    for r in rows:
        for key in ("pred","top"):
            r[key] = {k:r[key][k] for k in keep}
    times = {}
    for kind in KINDS:
        for label in LABELS:
            arm = kind+label
            ids = torch.as_tensor(words[cell+"_"+arm],device="cuda")
            times[arm] = read(reader,rows,arm,reader.embed(ids))
            controls(rows,arm)
            item = scores(rows,arm)
            print(cell,arm,"correct",item["rows"],"panels",item["panels"],flush=True)
    return dict(rows=rows,scores={k:scores(rows,k) for k in rows[0]["pred"]},timing=times,
                pairs=compare(rows,times,seed=638),extra=extra(rows,untouched,sample))


@torch.no_grad()
def run(prior,codes,books,incoming,moments,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    info = sources(prior,codes,books,incoming,moments)
    reader = Reader(qwen)
    require(reader.info==info==proof["reader"],"reader")
    reference = load(moments/"test.json")["cells"]
    labels = [dict(article=" ".join(sorted(grammar(r["event"]))))
              for r in reference["old"]["rows"][::8]]
    sample = paired(labels,range(len(labels)),seed=638)
    with np.load(out/"words.npz",allow_pickle=False) as words:
        cells = {k:ask(reader,words,k,reference[k],sample) for k in CELLS}
    decisions = {}
    for label in LABELS:
        d = decision(cells,label)
        d["improved"] = all(c["diff"]["ci95"][0]>0 for c in
                            cells["new"]["extra"]["Raw"+label].values())
        decisions[label] = d
    verify(out,spec)
    sources(prior,codes,books,incoming,moments)
    require(not (out/"test.json").exists(),"fresh run")
    save(out/"test.json",dict(cells=cells,decision=decisions,peak_bytes=torch.cuda.max_memory_allocated()))
    print("F638",decisions)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
