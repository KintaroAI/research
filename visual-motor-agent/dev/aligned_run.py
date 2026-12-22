"""Task 00327. Vary only the observation used for the writer key."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from retime_run import assign
from spread_run import ORDERS, WORLDS
from stream_live import save
from tempo_inputs import CONDITIONS, N
from tempo_run import BLOCKS

METHODS = ("Raw","Aligned")
SETS = ("Develop","Fresh")


def summarize(results):
    passes,errors = {},{}
    for j,m in enumerate(METHODS):
        parts = [[r[j] for cond in group for r in cond] for group in (results[:8],results[8:])]
        passes[m] = [sum(row["passed"] for row in part) for part in parts]
        errors[m] = [sum(3*N-sum(row["correct"]) for row in part) for part in parts]
    return dict(results=results,passes=passes,errors=errors,
                advance=(passes["Aligned"][0]==48 and passes["Aligned"][1]>=120 and
                         2*errors["Aligned"][1]<=errors["Raw"][1]))


def run(out,parent,cal,prior):
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    x = np.load(out/"keys.npy",mmap_mode="r")
    with np.load(out/"inputs.npz") as f:
        flags = f["loss"].sum(-1)>limit
    with np.load(parent/"keys.npz") as f:
        cases = {w:f[w] for w in WORLDS}
    shape = (len(SETS),len(CONDITIONS),len(ORDERS),len(METHODS))
    arrays = dict(flags=flags,chosen=np.empty((*shape,3*N),np.uint8))
    arrays.update({w:np.empty((*shape,3*N),bool) for w in ("requests","temporary")})
    arrays.update({w:np.empty((*shape,len(v)),np.uint8) for w,v in cases.items()})
    with np.load(prior/"routes.npz") as f:
        np.testing.assert_array_equal(flags[0],f["flags"][:,1],strict=True)
        controls = {w:f[w][:,:,3] for w in arrays if w!="flags"}
    report = {}
    for c,label in enumerate(SETS):
        results = []
        for i,name in enumerate(CONDITIONS):
            cond = []
            for j,order in enumerate(ORDERS):
                idx = np.concatenate([BLOCKS[k] for k in order])
                rows = []
                for k in range(len(METHODS)):
                    data,row = assign(x[c,i,k,idx],flags[c,i],idx,2,cases)
                    for w,r in data.items():
                        arrays[w][c,i,j,k] = r
                        if c==k==0:
                            np.testing.assert_array_equal(controls[w][i,j],r,strict=True)
                    rows.append(row)
                cond.append(rows)
            results.append(cond)
            print(label,name,[sum(row[k]["passed"] for row in cond) for k in range(2)],flush=True)
        report[label] = summarize(results)
        print(label,{k:v for k,v in report[label].items() if k!="results"},flush=True)
    report["advance"] = all(report[k]["advance"] for k in SETS)
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",report,False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent","cal","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
