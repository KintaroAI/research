"""Task 00321. Learn the routing statistics from an unlabelled continuous history."""
import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from radius_run import policies,widths
from spread_inputs import feature
from spread_run import read
from stream_live import save
from unbroken_inputs import LENGTH,STARTS
from window_run import assign

POLICIES = ("Radius","Visual","Last","Seven")
WORLDS = ("D","Discs","A")
PACES = ("Stable","Rapid","Motion")


def indices(start,length=LENGTH):
    # Row 0 is the 32-frame window ending at the 32nd observation of this order.
    return (start+np.arange(length-31))%length


def marks(probe):
    require(probe.ndim==1 and len(probe)>=7 and probe.dtype==bool,"Expected observed votes")
    last = probe[6:]
    majority = np.lib.stride_tricks.sliding_window_view(probe,7).sum(1)>=4
    return np.stack((np.zeros_like(last),np.zeros_like(last),last,majority))


def features(clips):
    # Only the first six four-frame clips of a completed example supply the key.
    n = len(clips)
    keys = np.empty((n,4096),np.float64)
    for t in range(0,n,64):
        pos = np.arange(t,min(n,t+64))[:,None]
        keys[t:t+64] = feature(clips[(pos+np.arange(0,24,4))%n])
    return keys


def handoffs(labels,pace,chosen):
    onsets = np.flatnonzero(labels[1:]!=labels[:-1])+1
    lags,by_pace = [],[[] for _ in PACES]
    for a,b in zip(onsets,np.r_[onsets[1:],len(labels)],strict=True):
        start = max(37,int(a))
        end = int(b)
        lag = -1
        if end-start>=8:
            path = chosen[start-37:end-37]==labels[a]
            ready = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(path,8).all(1))
            if len(ready):
                lag = int(ready[0]+start-a)
        lags.append(lag)
        by_pace[pace[a]].append(lag)
    return lags,by_pace


def score(labels,pace,choices,held,fixed):
    end = labels[37:]
    require(choices.shape==end.shape and (choices<3).all(),"Unexpected choices")
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)[6:]==0
    confusion = np.bincount(3*end[pure]+choices[pure],minlength=9).reshape(3,3)
    mapping = (0,1,2) if fixed else max(permutations(range(3)),key=lambda p:
                                      sum(int(confusion[j,k]) for j,k in enumerate(p)))
    assigned = np.argsort(mapping)[choices]
    matrix = confusion[:,mapping]
    mixed = np.bincount(3*end[~pure]+assigned[~pure],minlength=9).reshape(3,3)
    first = [38+int((choices==j).argmax()) if np.any(choices==j) else -1 for j in range(3)]
    edges = np.flatnonzero(np.r_[True,~pure|(assigned==end),True])
    longest = int(np.diff(edges).max()-1)
    changes = int((choices[:-1]!=choices[1:]).sum())
    lags,by_pace = handoffs(labels,pace,assigned)
    opened = [int((held[w]==mapping[j]).sum()) for j,w in enumerate(WORLDS)]
    passed = (bool((100*np.diag(matrix)>=99*matrix.sum(1)).all()) and longest<=8
              and 100*sum(0<=k<=31 for k in lags)>=95*len(lags)
              and all(100*x>=95*len(held[w]) for x,w in zip(opened,WORLDS,strict=True)))
    return dict(mapping=list(mapping),first=first,pure=matrix.tolist(),mixed=mixed.tolist(),
                longest=longest,changes=changes,open=opened,lags=lags,pace=by_pace,passed=passed)


def run(out,parent,full,cal):
    with np.load(parent/"keys.npz") as f:
        held = {w:f[w] for w in WORLDS}
    with np.load(full/"Guard"/"selection.npz") as f:
        totals = f["sums"][-1]
    r = widths(full)
    centers = totals/np.linalg.norm(totals,axis=1,keepdims=True)
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    probe = np.load(out/"loss.npy").sum(1)>threshold
    keys = features(np.load(out/"clips.npy",mmap_mode="r"))
    shape = (len(STARTS),len(POLICIES))
    dest = dict(chosen=np.empty((*shape,LENGTH-37),np.uint8),
                flags=np.empty((*shape,LENGTH-37),bool),sums=np.empty((*shape,3,4096),np.float64))
    dest.update({w:np.empty((*shape,len(x)),np.uint8) for w,x in held.items()})
    for i,start in enumerate(STARTS):
        ix = indices(start)
        flags = dest["flags"][i] = marks(probe[ix])
        visible = keys[ix[6:]]
        for j,name in enumerate(POLICIES):
            if name=="Radius":
                choices,final = policies(visible@centers.T,r)[1],totals
            else:
                choices,states = assign(visible,flags[j],{len(visible)})
                final = states[-1]
            dest["chosen"][i,j],dest["sums"][i,j] = choices,final
            for w,x in held.items():
                dest[w][i,j] = read(final[None],x)[0]
            print(start,name,"choices",np.bincount(choices,minlength=3),flush=True)
        del visible
    save(out/"routes.npz",dest)
    # Ground truth becomes available only here.
    results = []
    with np.load(out/"stream.npz") as f:
        for i,start in enumerate(STARTS):
            labels,pace = np.roll(f["labels"],-start),np.roll(f["pace"],-start)
            rows = {}
            for j,name in enumerate(POLICIES):
                reads = {w:dest[w][i,j] for w in WORLDS}
                row = score(labels,pace,dest["chosen"][i,j],reads,name=="Radius")
                rows[name] = row
                print(start,name,row["pure"],row["open"],row["passed"],flush=True)
            results.append(rows)
    preferred = next((m for m in POLICIES[1:] if all(r[m]["passed"] for r in results)),None)
    archive(out/"summary.json",dict(results=results,preferred=preferred),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","full","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
