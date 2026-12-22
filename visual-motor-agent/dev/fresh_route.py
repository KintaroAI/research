"""Task 00347. Allocate compact keys and shared low-error slots on demand."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import verify
from bound_route import admission
from buffer_train import KEYS
from contest_train import SELECTION
from priming_audit import require
import return_inputs as I
from stream_live import save
import veto_route as R

ARMS = ("Loaded","Empty")
SOURCE = {"clips":"5d7709dc2deb30202fc5708865883d2dc636eef846e252218f2b94525b6f0ebd",
          "loss":"1d238485e4aa4ff0c84ad6b4b8366fa6636c7a3e291d2655ef7da05c1115ee2b"}


def opening(arm,split):
    require(arm in ARMS,"Unknown opening")
    if arm=="Empty":
        return (np.zeros((4,4096),np.float32),np.zeros(4,np.int64),np.zeros(4,np.int64),
                np.full(4,R.REFUSE,np.uint8))
    with np.load(verify(split/"Split/selection.npz",SELECTION)) as f:
        return (*(f[k][0].copy() for k in ("sums","counts","high")),f["mapping"].copy())


def available(counts,high,mapping,flag):
    empty = np.flatnonzero(counts==0)
    if not len(empty):
        return None
    familiar = np.flatnonzero((counts>0)&(2*high<=counts))
    if not flag and len(familiar):
        return int(empty[0]),int(mapping[familiar[0]])
    dst = next((j for j in range(3) if j not in mapping),None)
    return None if dst is None else (int(empty[0]),dst)


def allocate(clips,flags,sums,counts,high,mapping,ticks):
    n = len(flags)
    require(n==ticks[-1] and ticks[0]==0 and min(ticks[1:])>31 and np.all(np.diff(ticks)>0)
            and np.array_equal(mapping==R.REFUSE,counts==0),"Bad initial state")
    chosen = np.full(n,R.REFUSE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    requests,held = np.zeros((2,n),bool)
    states = [(sums.copy(),counts.copy(),high.copy(),mapping.copy())]
    last,streak,requested = R.REFUSE,0,None
    # Only windows ending at tick 32 or later have a complete observed past.
    for a,xx in R.batches(clips[31:],n-31):
        for t,x in enumerate(xx,a+31):
            scores = R.similarities(sums,counts,high,x,flags[t])
            j,similarity[t],threshold[t] = admission(scores,last,sums,counts,flags[t],True,.05)
            free = available(counts,high,mapping,flags[t]) if j==R.REFUSE else None
            if free is None:
                requested,streak = None,0
            else:
                requests[t] = True
                streak = streak+1 if requested==flags[t] else 1
                requested = flags[t]
                held[t] = streak<32
                if not held[t]:
                    j,destination = free
                    mapping[j] = destination
                    requested,streak = None,0
            last = chosen[t] = j
            if j!=R.REFUSE:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[t]
            if t+1 in ticks:
                states.append((sums.copy(),counts.copy(),high.copy(),mapping.copy()))
    snaps = {k:np.stack(v) for k,v in zip(("sums","counts","high","mapping"),zip(*states),strict=True)}
    return dict(**snaps,ticks=np.asarray(ticks,np.int64),chosen=chosen,similarity=similarity,
                threshold=threshold,requests=requests,held=held)


def mapped(record,parent,extra):
    R.lookup(record,parent,{"E":extra})
    for w in I.WORLDS:
        name = w+"_route"
        raw = record[name]
        raw[record["counts"].sum(1)==0] = R.REFUSE
        rows = np.c_[record["mapping"],np.zeros(len(raw),np.uint8)]
        record["raw_"+name] = raw
        record[name] = np.take_along_axis(rows,np.minimum(raw,4),axis=1)
        require((record[name]<3).all(),"Reading an uncommitted key")


def schedule(record):
    chosen = record["chosen"]
    writes = np.full(len(chosen),3,np.uint8)
    # Key-to-slot associations never change after recruitment. No key can be
    # consulted until its first non-held proposal.
    mapping = record["mapping"][-1]
    last,streak = R.REFUSE,0
    for t,j in enumerate(chosen):
        if j==R.REFUSE:
            streak = 0
        elif record["requests"][t]:
            require(t>=31 and record["held"][t-31:t].all() and not record["held"][t],
                    "Unconfirmed opening")
            streak = 32
        else:
            streak = streak+1 if last==j else 1
        if streak>=32:
            require(mapping[j]<3,"Unknown slot")
            writes[t] = mapping[j]
        last = j
    return writes


def route(out,previous,split,parent,cal,arms,end):
    out.mkdir(parents=True,exist_ok=True)
    clips,flags = R.observed(previous,SOURCE,R.threshold(cal),end)
    ticks = [t for t in I.SAVES if t<=end]
    plans = {a:allocate(clips,flags,*opening(a,split),ticks) for a in arms}
    shutil.copyfile(verify(previous/"letter_keys.npy",KEYS),out/"letter_keys.npy")
    extra = np.load(out/"letter_keys.npy")
    for arm,q in plans.items():
        mapped(q,parent,extra)
        (out/arm).mkdir()
        save(out/arm/"selection.npz",q)
        print(arm,"Committed",np.flatnonzero(q["requests"] & ~q["held"])+1,
              "roles",q["mapping"][-1],"writes",np.bincount(schedule(q),minlength=4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","split","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
