"""Task 00316. Use the latest observed targets only to assign learning."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from familiarity_run import select
from spread_run import ORDERS, VISITS, WORLDS, assess, read
from stream_live import save
from window_inputs import METHODS


def assign(keys,marks,ends):
    sums = np.zeros((3,keys.shape[1]),np.float64)
    counts = np.zeros(3,np.int64)
    seen = np.zeros_like(counts)
    chosen = np.empty(len(keys),np.uint8)
    snapshots = []
    prev = None
    for i,(x,flag) in enumerate(zip(keys,marks,strict=True)):
        j = select(sums,counts,seen,x,flag,prev)
        chosen[i] = prev = j
        sums[j] += x
        counts[j] += 1
        seen[j] += flag
        if i+1 in ends:
            snapshots.append(sums.copy())
    return chosen,np.stack(snapshots)


def verdict(results):
    passes = {m:sum(r[k]["passed"] for phase in results for r in phase) for k,m in enumerate(METHODS)}
    advance = (passes["Full"]==18 and passes["Short"]<18
               and all(r[2]["correct"]>=1630 for r in results[-1]))
    return dict(results=results,passes=passes,advance=advance)


def run(out,parent,cal):
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(parent/"keys.npz") as f,np.load(cal/"fresh.npz") as g:
        keys = [*f["features"],g["features"]]
        cases = {w:f[w] for w in WORLDS}
    with np.load(out/"timing.npz") as f:
        flags = f["loss"].sum(-1)>threshold
    shape = (3,6,3)
    arrays = dict(chosen=np.empty((*shape,1632),np.uint8))
    arrays.update({w:np.empty((*shape,4,len(k)),np.uint8) for w,k in cases.items()})
    blocks = np.split(np.arange(1632),np.cumsum([n for _,_,n in VISITS[:-1]]))
    results = []
    for i,x in enumerate(keys):
        by_order = []
        for j,order in enumerate(ORDERS):
            index = np.concatenate([blocks[b] for b in order])
            ends = set(np.cumsum([len(blocks[b]) for b in order]))
            rows = []
            for k in range(3):
                choices,sums = assign(x[index],flags[i,index,k],ends)
                # Open evaluation uses only the existing 24-frame keys.
                routes = {w:read(sums,v) for w,v in cases.items()}
                arrays["chosen"][i,j,k] = choices
                for w,r in routes.items():
                    arrays[w][i,j,k] = r
                rows.append(assess(choices,routes,order))
            by_order.append(rows)
            print(i,order,[(r["correct"],r["longest"],r["passed"]) for r in rows],flush=True)
        results.append(by_order)
    with np.load(cal/"routes.npz") as f:
        np.testing.assert_array_equal(arrays["chosen"][:,:,0],f["chosen"][:,:,0],strict=True)
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",verdict(results),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
