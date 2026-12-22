"""Task 00314. Give visually similar slots with matching familiarity priority."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from spread_run import ORDERS, VISITS, WORLDS, assess
from stream_live import save

METHODS = ("Visual","Relative","Absolute")


def mark(method,loss):
    require(loss.shape[-2:]==(2,2) and np.isfinite(loss).all() and (loss>=0).all(),"Invalid errors")
    scores = loss.sum(-1)
    if method=="Visual":
        return np.zeros(scores.shape[:-1],bool)
    if method=="Relative":
        return scores[...,0]>=scores[...,1]
    if method=="Absolute":
        return scores[...,0]>.125
    raise ValueError("Unknown mark")


def select(sums,counts,unfamiliar,x,flag,previous):
    used = np.flatnonzero(counts)
    if not len(used):
        return 0
    valid = used[(2*unfamiliar[used]>counts[used])==flag]
    empty = np.flatnonzero(counts==0)
    if not len(valid):
        if len(empty):
            return int(empty[0])
        valid = used
    similarity = np.full(3,-np.inf)
    similarity[valid] = (sums[valid]@x)/np.linalg.norm(sums[valid],axis=1)
    best = int(similarity.argmax())
    if len(empty) and similarity[best]<.5:
        return int(empty[0])
    if previous is not None and similarity[best]-similarity[previous]<=.05:
        return previous
    return best


def deploy(sums,counts,unfamiliar,x,flags):
    """No recruitment, state changes or preferred writer on open histories."""
    used = np.flatnonzero(counts)
    scores = (sums[used] @ x.T)/np.linalg.norm(sums[used],axis=1,keepdims=True)
    allowed = (2*unfamiliar[used]>counts[used])[:,None]==flags
    allowed[:,~allowed.any(0)] = True
    scores[~allowed] = -np.inf
    return used[scores.argmax(0)].astype(np.uint8)


def simulate(keys,marks,cases,flags,ends):
    sums = np.zeros((3,keys.shape[1]),np.float64)
    counts = np.zeros(3,np.int64)
    seen = np.zeros_like(counts)
    chosen = np.empty(len(keys),np.uint8)
    routes = {w:[] for w in WORLDS}
    prev = None
    for i,(x,flag) in enumerate(zip(keys,marks,strict=True)):
        j = select(sums,counts,seen,x,flag,prev)
        chosen[i] = prev = j
        sums[j] += x
        counts[j] += 1
        seen[j] += flag
        if i+1 in ends:
            for w in WORLDS:
                routes[w].append(deploy(sums,counts,seen,cases[w],flags[w]))
    return chosen,{w:np.stack(v) for w,v in routes.items()}


def run(out,parent):
    with np.load(parent/"keys.npz") as f:
        keys = f["features"]
        cases = {w:f[w] for w in WORLDS}
    with np.load(out/"probe.npz") as f:
        probes = dict(f)
    shape = (2,6,3)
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
            for k,method in enumerate(METHODS):
                seen = mark(method,probes["features"][i])
                flags = {w:mark(method,probes[w]) for w in WORLDS}
                choices,routes = simulate(x[index],seen[index],cases,flags,ends)
                arrays["chosen"][i,j,k] = choices
                for w,r in routes.items():
                    arrays[w][i,j,k] = r
                rows.append(assess(choices,routes,order))
            by_order.append(rows)
            print(i,order,[(r["correct"],r["longest"],r["passed"]) for r in rows],flush=True)
        results.append(by_order)
    passes = {m:sum(r[k]["passed"] for v in results for r in v) for k,m in enumerate(METHODS)}
    robust = {m:a==12 for m,a in passes.items()}
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",dict(results=results,passes=passes,robust=robust,
                                    advance=robust["Relative"] and not robust["Visual"]),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
