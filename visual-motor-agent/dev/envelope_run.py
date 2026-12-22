"""Task 00315. Reuse the same allocation rule with thresholds from earlier updates."""
import argparse
import json
from pathlib import Path

import numpy as np

from envelope_threshold import METHODS
from familiarity_run import simulate
from folio_eval import archive
from spread_run import ORDERS, VISITS, WORLDS, assess
from stream_live import save


def verdict(results):
    passes,qualified = {},{}
    for k,m in enumerate(METHODS):
        passes[m] = sum(int(row[k]["passed"]) for phase in results for row in phase)
        qualified[m] = passes[m]==18 and all(row[k]["correct"]>=1630 for row in results[-1])
    return dict(results=results,passes=passes,qualified=qualified,advance=qualified["Maximum"])


def marks(loss,threshold):
    return loss[...,0,:].sum(-1)>threshold


def screen(phases,cases,openings,limits):
    shape = (len(phases),6,len(limits))
    arrays = dict(chosen=np.empty((*shape,1632),np.uint8))
    arrays.update({w:np.empty((*shape,4,len(k)),np.uint8) for w,k in cases.items()})
    blocks = np.split(np.arange(1632),np.cumsum([n for _,_,n in VISITS[:-1]]))
    results = []
    for i,(features,loss) in enumerate(phases):
        by_order = []
        for j,order in enumerate(ORDERS):
            index = np.concatenate([blocks[b] for b in order])
            ends = set(np.cumsum([len(blocks[b]) for b in order]))
            rows = []
            for k,threshold in enumerate(limits):
                seen = marks(loss,threshold)
                flags = {w:marks(openings[w],threshold) for w in WORLDS}
                chosen,routes = simulate(features[index],seen[index],cases,flags,ends)
                arrays["chosen"][i,j,k] = chosen
                for w,r in routes.items():
                    arrays[w][i,j,k] = r
                rows.append(assess(chosen,routes,order))
            by_order.append(rows)
            print(i,order,[(r["correct"],r["longest"],r["passed"]) for r in rows],flush=True)
        results.append(by_order)
    return results,arrays


def load(out,parent,prior):
    with np.load(parent/"keys.npz") as f:
        cases = {w:f[w] for w in WORLDS}
        keys = f["features"]
    with np.load(prior/"probe.npz") as f:
        probes = dict(f)
    phases = list(zip(keys,probes["features"],strict=True))
    with np.load(out/"fresh.npz") as f:
        phases.append((f["features"],f["loss"]))
    return phases,cases,probes


def run(out,parent,prior):
    bounds = json.loads((out/"bounds.json").read_text())["thresholds"]
    results,arrays = screen(*load(out,parent,prior),[bounds[m] for m in METHODS])
    with np.load(prior/"routes.npz") as f:
        for k,v in arrays.items():
            np.testing.assert_array_equal(v[:2,:,2],f[k][:,:,2],strict=True)
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",verdict(results),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
