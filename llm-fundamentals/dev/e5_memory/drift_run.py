"""F636. Test new acquisition and storage survival at frozen addresses."""
from pathlib import Path
import sys

import numpy as np
import torch

from memory_reader import Reader
from .audit import require, load, save
from .campaign import verify
from .drift_cases import CELLS, ORIGINAL, grammar, queries, validate
from .drift_fit import SNAPSHOTS, checkpoint
from .drift_gate import confirm
from .drift_path import controls, diagnostic, project, read, record, scores, verify_reference
from .graph_score import paired
from .read_fit import load_adapter
from .read_path import configure, evaluate
from .read_scores import values


def compare(rows,arms,seed=636):
    def group(r):
        people = grammar(r["event"])
        return " ".join(sorted(ORIGINAL.get(x,x) for x in people))
    panel = [dict(article=group(r)) for r in rows[::8]]
    require(len({r["article"] for r in panel})==24 and len(panel)==128,"clusters")
    sample = paired(panel,range(128),seed=seed)
    pairs = {}
    for arm in arms:
        _,ok = values(rows,"owner",arm)
        compare_to = ["Text","Raw0",arm+"Fixed",arm+"Unrelated"]
        if arm.startswith("Byte"):
            compare_to.append("Byte0")
        pairs[arm] = {}
        for other in compare_to:
            _,base = values(rows,"owner",other)
            pairs[arm][other] = dict(retained=int((ok&base).sum()),lost=int((~ok&base).sum()),
                                      gained=int((ok&~base).sum()),diff=sample(ok.astype(int)-base))
    return pairs


def decision(cells,last="4096",first="0"):
    prior = cells["old"]
    new = cells["new"]
    arm = "Raw"+last
    pairs = new["pairs"][arm]
    acquired = (new["scores"][arm]["rows"]>=.70*1024 and
                2*pairs["Text"]["retained"]>=new["scores"]["Text"]["panels"] and
                pairs["Raw"+first]["gained"]-pairs["Raw"+first]["lost"]>=16 and
                all(pairs[k]["diff"]["ci95"][0]>0 for k in ("Raw"+first,arm+"Fixed",arm+"Unrelated")))
    raw = prior["pairs"][arm]["Raw"+first]["retained"]
    compact = prior["pairs"]["Byte"+last]
    byte = (compact["Raw"+first]["retained"]>=107 and
            10*compact["Byte"+first]["retained"]>=9*prior["scores"]["Byte"+first]["panels"])
    return dict(acquired=acquired,retained=raw>=107,byte_pass=byte)


def measure(reader,rows,model,prior,out,cell,arm,table,train,union,ids):
    x = record(prior,out,cell,"test",arm.startswith("Byte"))
    soft,slots = project(reader,model,table,train,x)
    timing = read(reader,rows,arm,soft)
    controls(rows,arm)
    hit = scores(rows,arm)
    print(cell,arm,"rows",hit["rows"],"panels",hit["panels"],flush=True)
    return timing,diagnostic(slots,reader,union,ids)


def text_panel(reader,prior,out,cell):
    rows = list(queries("test",cell))
    validate(rows,"test",cell)
    ids = np.load(prior/"test_ids.npy" if cell=="old" else out/(cell+"_test_ids.npy"))
    result = evaluate(reader,rows,ids,"owner")
    require(result["qualified"],(cell,"main text gate"))
    return result,ids


def projection_data(prior,out):
    table = torch.as_tensor(np.load(prior/"table.npy"),device="cuda")
    train = np.load(prior/"train_ids.npy")
    union = np.concatenate([train,np.load(out/"train_ids.npy")])
    return table,train,union


def replay(reader,prior,out,old,table,train):
    model = load_adapter(prior,"cuda")
    saved = {}
    rows = list(queries("test","old"))
    for arm in ("Raw0","Byte0"):
        x = record(prior,out,"old","test",arm=="Byte0")
        soft,_ = project(reader,model,table,train,x)
        read(reader,rows,arm,soft)
        a = [{k:r[k][arm] for k in ("pred","top")} for r in rows]
        require(a==[{k:r[k][arm] for k in ("pred","top")} for r in old],"rollback")
        saved[arm] = a
    save(out/"replay.json",saved)


@torch.no_grad()
def run(prior,codes,books,e5,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    info = confirm(prior,codes,books)
    require(not (out/"test.json").exists(),"fresh evaluation")
    reader = Reader(qwen)
    require(reader.info==info==proof["reader"],"reader versions")
    table,train,union = projection_data(prior,out)
    before = load(codes/"summary.json")["rows"]
    # Qualify every main prompt before comparing projections. Keep the archive immutable.
    data = {cell:text_panel(reader,prior,out,cell) for cell in CELLS}
    cells = {}
    for cell,(result,ids) in data.items():
        primary = cell in ("old","new")
        rows = result["rows"]
        diag = {}
        for step in (0,*(SNAPSHOTS if primary else (4096,))):
            path = prior if step==0 else checkpoint(out,step)
            model = load_adapter(path,"cuda")
            for codec in (("Raw","Byte") if primary and step in (0,4096) else ("Raw",)):
                arm = codec+str(step)
                result["timing"][arm],diag[arm] = measure(
                    reader,rows,model,prior,out,cell,arm,table,train,union,ids)
                if cell=="old" and step==0:
                    verify_reference(rows,before,arm,codec)
        result["diagnostic"] = diag
        result["pairs"] = compare(rows,diag)
        result["scores"] = {arm:scores(rows,arm) for arm in rows[0]["pred"]}
        validate(rows,"test",cell)
        cells[cell] = result
    replay(reader,prior,out,cells["old"]["rows"],table,train)
    verify(out,spec)
    confirm(prior,codes,books)
    conclusion = decision(cells)
    print("Frozen version replayed both formats.",conclusion,flush=True)
    save(out/"test.json",dict(cells=cells,peak_bytes=torch.cuda.max_memory_allocated(),**conclusion))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
