"""F637. Give every solved linear map the identical raw and compact records."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from .audit import require, load, save
from .campaign import verify
from .drift_cases import validate
from .drift_path import scores
from .drift_run import projection_data, compare, decision, measure
from .graph_score import paired
from .moments import METHODS, SEED
from .moments_gate import sources
from .read_cases import grammar
from .read_fit import load_adapter
from .read_path import configure
from .read_scores import values


def paired_methods(result,original):
    groups = [{"article":" ".join(sorted(grammar(r["event"])))} for r in original[::8]]
    sample = paired(groups,range(128),seed=SEED)
    out = {}
    for kind in ("Raw","Byte"):
        _,main = values(result,"owner",kind+"Full")
        for label in ("Zero","Diagonal"):
            _,control = values(result,"owner",kind+label)
            out[kind+label] = dict(gained=int((main&~control).sum()),lost=int((~main&control).sum()),
                                   diff=sample(main.astype(int)-control))
    return out


def study(reader,prior,incoming,models,reference,table,train,union,seed=SEED):
    data = {}
    for cell in ("old","new"):
        rows = reference[cell]["rows"]
        validate(rows,"test",cell)
        # Use only previously verified controls and the exact zero-step predictions.
        keep = ("Text","Empty","ReverseText","Raw0","Byte0")
        for r in rows:
            for key in ("pred","top"):
                r[key] = {k:r[key][k] for k in keep}
        ids = np.load(prior/"test_ids.npy" if cell=="old" else incoming/"new_test_ids.npy")
        times,diagnostics = {},{}
        for label,model in models.items():
            for kind in ("Raw","Byte"):
                arm = kind+label
                times[arm],diagnostics[arm] = measure(
                    reader,rows,model,prior,incoming,cell,arm,table,train,union,ids)
        validate(rows,"test",cell)
        pairs = compare(rows,diagnostics,seed)
        data[cell] = dict(rows=rows,scores={k:scores(rows,k) for k in rows[0]["pred"]},
                          pairs=pairs,diagnostic=diagnostics,timing=times)
    return data


@torch.no_grad()
def run(prior,codes,books,incoming,qwen,out,spec):
    configure()
    proof = verify(out,spec)
    info = sources(prior,codes,books,incoming)
    reader = Reader(qwen)
    require(info==reader.info==proof["reader"],"reader")
    models = {label:load_adapter(out/label,"cuda") for label in METHODS}
    reference = load(incoming/"test.json")["cells"]
    cells = study(reader,prior,incoming,models,reference,*projection_data(prior,incoming))
    result = {m:decision(cells,m) for m in METHODS}
    for cell in cells.values():
        cell["comparison"] = paired_methods(cell["rows"],cells["old"]["rows"])
    verify(out,spec)
    sources(prior,codes,books,incoming)
    print("Outcomes",result)
    require(not (out/"test.json").exists(),"fresh results")
    save(out/"test.json",dict(cells=cells,decision=result,seed=SEED,
                             peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
