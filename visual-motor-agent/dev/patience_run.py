"""Task 00322. Count uninterrupted requests before recruiting a spare context."""
import argparse
import json
from pathlib import Path

import numpy as np

from familiarity_run import select
from folio_eval import archive
from priming_audit import require
from spread_run import read
from stream_live import save
import unbroken_run as U

DELAYS = dict(One=1,Eight=8,Sixteen=16,ThirtyTwo=32)


def fallback(sums,counts,high,x,flag,prev):
    used = np.flatnonzero(counts)
    match = used[(2*high[used]>counts[used])==flag]
    if not len(match):
        match = used
    scores = np.full(len(counts),-np.inf)
    scores[match] = (sums[match]@x)/np.linalg.norm(sums[match],axis=1)
    best = int(scores.argmax())
    return prev if scores[best]-scores[prev]<=.05 else best


def route(keys,flags,delay):
    require(delay>=1 and len(keys)==len(flags),"Invalid delay or marks")
    sums = np.zeros((3,keys.shape[1]),np.float64)
    counts,high = np.zeros((2,3),np.int64)
    choices = np.empty(len(keys),np.uint8)
    request,held = np.zeros((2,len(keys)),bool)
    previous,streak = None,0
    for i,(x,flag) in enumerate(zip(keys,flags,strict=True)):
        j = select(sums,counts,high,x,flag,previous)
        request[i] = counts[j]==0
        streak = streak+1 if request[i] else 0
        if i and 0<streak<delay:
            held[i] = True
            j = fallback(sums,counts,high,x,flag,previous)
        else:
            streak = 0
        choices[i] = previous = j
        counts[j] += 1
        sums[j] += x
        high[j] += flag
    return choices,request,held,sums,counts,high


def result(rows):
    return dict(results=rows,advance=all(r["Sixteen"]["passed"] for r in rows)
                and not all(r["One"]["passed"] for r in rows))


def run(out,prior,parent,cal):
    with np.load(parent/"keys.npz") as f:
        held = {w:f[w] for w in U.WORLDS}
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    probe = np.load(prior/"loss.npy").sum(1)>threshold
    keys = U.features(np.load(prior/"clips.npy",mmap_mode="r"))
    shape = (len(U.STARTS),len(DELAYS))
    size = (*shape,U.LENGTH-37)
    dest = dict(chosen=np.empty(size,np.uint8),request=np.empty(size,bool),
                held=np.empty(size,bool),sums=np.empty((*shape,3,4096),np.float64))
    dest.update({w:np.empty((*shape,len(x)),np.uint8) for w,x in held.items()})
    stats = []
    for i,start in enumerate(U.STARTS):
        ix = U.indices(start)[6:]
        flags = probe[ix]
        visible = keys[ix]
        stats.append([])
        for j,(name,n) in enumerate(DELAYS.items()):
            choices,request,wait,final,counts,high = route(visible,flags,n)
            dest["chosen"][i,j] = choices
            dest["request"][i,j],dest["held"][i,j] = request,wait
            dest["sums"][i,j] = final
            for w,x in held.items():
                dest[w][i,j] = read(final[None],x)[0]
            stats[i].append(dict(counts=counts.tolist(),high=high.tolist(),held=int(wait.sum()),
                                 requests=int(request.sum())))
            print(i,name,stats[i][-1],flush=True)
        del visible
    with np.load(prior/"routes.npz") as f:
        for k in ("chosen","sums",*U.WORLDS):
            np.testing.assert_array_equal(f[k][:,2],dest[k][:,0],strict=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"routes.npz",dest)
    results = []
    with np.load(prior/"stream.npz") as f:
        for i,start in enumerate(U.STARTS):
            labels,pace = np.roll(f["labels"],-start),np.roll(f["pace"],-start)
            rows = {}
            for j,name in enumerate(DELAYS):
                reads = {w:dest[w][i,j] for w in U.WORLDS}
                row = U.score(labels,pace,dest["chosen"][i,j],reads,False)
                rows[name] = dict(**row,**stats[i][j])
                print(start,name,row["first"],row["pure"],row["open"],row["passed"],flush=True)
            results.append(rows)
    archive(out/"summary.json",result(results),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","prior","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
