"""Task 00356. Hold key updates fixed while changing eligibility to train values."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import KEYS,verify
from cede_route import EXTRA,BREAKOUT_KEYS
from fourth_inputs import SAVES
from priming_audit import require
from relative_route import proposal
from repack_route import IDLE,NEAR,queries
from stream_live import save
import veto_route as R

SELECTION = "1a2ace8bb4794c58438fc38b741dda5d3983a597deca2f98ce0e45cebc81022b"
ARMS = ("Parked","Replace")


def opening(repack):
    with np.load(verify(repack/"Cede/selection.npz",SELECTION)) as f:
        return (*(f[k][-1].copy() for k in ("sums","counts","high","mapping")),f["chosen"][-31:])


def schedule(chosen,prefix,mapping,allowed):
    writes = np.full(len(chosen),IDLE,np.uint8)
    previous,streak = R.REFUSE,0
    for i,j in enumerate(np.concatenate([prefix,chosen]),-len(prefix)):
        streak = 0 if j==R.REFUSE else (streak+1 if j==previous else 1)
        previous = j
        if i>=0 and streak>=32 and mapping[j] in allowed:
            writes[i] = mapping[j]
    return writes


def advance(clips,flags,initial,ticks,residents):
    sums,counts,high,mapping,prefix = initial
    n = len(flags)
    require(len(prefix)==31 and (counts>0).all() and ticks[0]==0 and ticks[-1]==n,
            "Invalid starting state")
    chosen = np.full(n,R.REFUSE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    rescued = np.zeros(n,bool)
    previous = prefix[-1]
    def current():
        return sums.copy(),counts.copy(),high.copy(),mapping.copy()
    states = [current()]
    for a,xx in R.batches(clips,n):
        for i,x in enumerate(xx,a):
            j,similarity[i],threshold[i],rescued[i] = proposal(sums,counts,high,x,flags[i],previous)
            if j!=R.REFUSE and mapping[j] in residents:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[i]
            chosen[i] = previous = j
            if i+1 in ticks:
                states.append(current())
    snaps = {k:np.stack(v) for k,v in zip(("sums","counts","high","mapping"),zip(*states),strict=True)}
    empty = np.zeros(n,bool)
    return dict(**snaps,ticks=np.asarray(ticks,np.int64),chosen=chosen,similarity=similarity,
                threshold=threshold,requests=empty,held=empty,cede=empty,rescued=rescued,
                split=empty,parent=np.int64(residents[0]))


def route(out,repack,parent,cal,arms,end):
    from resident_train import SLOW
    with np.load(verify(repack/"Cede/slow_48000.npz",SLOW)) as f:
        residents = f["resident"].tolist()
    initial = opening(repack)
    clips = np.load(out/"clips.npy",mmap_mode="r")
    loss = np.load(out/"loss.npy")[:end]
    require(loss.shape==(end,2) and np.isfinite(loss).all(),"Invalid observations")
    flags = loss.sum(1)>R.threshold(cal)
    data = advance(clips,flags,initial,[t for t in SAVES if t<=end],residents)
    updates = {a:schedule(data["chosen"],initial[-1],initial[3],residents if a=="Parked" else range(4))
               for a in arms}
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,world in (("letter_keys.npy",EXTRA,"E"),("breakout_keys.npy",BREAKOUT_KEYS,"Breakout"),
                              ("nearby_keys.npy",NEAR,"F")):
        shutil.copyfile(verify(repack/name,digest),out/name)
        keys[world] = np.load(out/name)
    queries(data,keys)
    for a,writes in updates.items():
        (out/a).mkdir()
        save(out/a/"selection.npz",dict(data,writes=writes))
        print(a,"writes",np.bincount(writes,minlength=5),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","repack","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    route(**vars(p.parse_args()))
