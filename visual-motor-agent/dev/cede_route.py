"""Task 00351. Reclaim one familiar slot when the fixed reference can serve its keys."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import KEYS,verify
from bound_route import admission
from buffer_train import KEYS as EXTRA
from fourth_inputs import SAVES
from priming_audit import require
from stream_live import save
from vacant_route import BREAKOUT_KEYS
import veto_route as R

ARMS = ("Full","Cede")
SELECTION = "d94b234da4b8fc8801bb5d1ad1c43416f95fcea40adb668c84f6388394a1d246"
BASE = 3


def opening(fresh):
    with np.load(verify(fresh/"Empty/selection.npz",SELECTION)) as f:
        return (*(f[k][-1].copy() for k in ("sums","counts","high","mapping")),f["chosen"][-31:])


def candidate(counts,high,mapping):
    """Only release an adjustable slot entirely owned by multiple familiar keys."""
    for slot in range(BASE):
        keys = np.flatnonzero(mapping==slot)
        if len(keys)>=2 and (counts[keys]>0).all() and (2*high[keys]<=counts[keys]).all():
            return slot,keys
    return None


def release(sums,counts,high,mapping,option):
    slot,keys = option
    require(len(keys)==2,"Expected one pair at full capacity")
    kept,free = keys
    for state in (sums,counts,high):
        state[kept] += state[free]
        state[free] = 0
    mapping[kept] = BASE
    mapping[free] = slot
    return int(free)


def advance(arm,clips,flags,initial,ticks):
    sums,counts,high,mapping,prefix = initial
    require(arm in ARMS and len(prefix)==31 and (counts>0).all()
            and ticks[0]==0 and ticks[-1]==len(flags),"Invalid continuation")
    n = len(flags)
    chosen,writes = np.full(n,R.REFUSE,np.uint8),np.full(n,BASE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    requests,held,cede = np.zeros((3,n),bool)
    previous,streak = R.REFUSE,0
    for j in prefix:
        streak = 0 if j==R.REFUSE else (streak+1 if j==previous else 1)
        previous = j
    def current():
        return sums.copy(),counts.copy(),high.copy(),mapping.copy()
    states = [current()]
    waiting = 0
    for a,xx in R.batches(clips,n):
        for i,x in enumerate(xx,a):
            scores = R.similarities(sums,counts,high,x,flags[i])
            j,similarity[i],threshold[i] = admission(scores,previous,sums,counts,flags[i],True,.05)
            option = candidate(counts,high,mapping) if arm=="Cede" and flags[i] and j==R.REFUSE else None
            if option is None:
                waiting = 0
            else:
                requests[i] = True
                waiting += 1
                if waiting<32:
                    held[i] = True
                else:
                    require(i>=31 and (writes[i-31:i]==BASE).all(),"Private writer still active")
                    j = release(sums,counts,high,mapping,option)
                    cede[i] = True
                    waiting = 0
            if j==R.REFUSE:
                streak = 0
            else:
                streak = 32 if cede[i] else (streak+1 if previous==j else 1)
                if mapping[j]!=BASE:
                    sums[j] += x
                    counts[j] += 1
                    high[j] += flags[i]
                    if streak>=32:
                        writes[i] = mapping[j]
            chosen[i] = previous = j
            if i+1 in ticks:
                states.append(current())
    snaps = {k:np.stack(v) for k,v in zip(("sums","counts","high","mapping"),zip(*states),strict=True)}
    return dict(**snaps,ticks=np.asarray(ticks,np.int64),chosen=chosen,similarity=similarity,
                threshold=threshold,requests=requests,held=held,cede=cede,writes=writes)


def reader(sums,counts,high,mapping,keys):
    """Same cutoff as task 00349. The familiar destination may now be the frozen reference."""
    norm = np.linalg.norm(sums,axis=-1)
    require((norm>0).all() and (counts>0).all(),"Missing key")
    similarity = (sums@keys.T)/norm[:,None]
    best = similarity.argmax(0)
    special = 2*high>counts
    bounds = np.where(counts>=32,np.maximum(.50,norm/counts-.05),.50)
    weak = special[best] & (similarity.max(0)<bounds[best])
    familiar = np.unique(mapping[~special])
    require(len(familiar)==1,"Expected shared familiar destination")
    return np.where(weak,familiar[0],mapping[best]).astype(np.uint8)


def route(out,fresh,parent,cal,veto,arms,end):
    loss = np.load(out/"loss.npy")[:end]
    require(loss.shape==(end,2) and np.isfinite(loss).all(),"Missing frozen errors")
    flags = loss.sum(1)>R.threshold(cal)
    clips = np.load(out/"clips.npy",mmap_mode="r")
    ticks = [t for t in SAVES if t<=end]
    plans = {a:advance(a,clips,flags,opening(fresh),ticks) for a in arms}
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for folder,name,digest,world in ((fresh,"letter_keys.npy",EXTRA,"E"),
                                      (veto,"breakout_keys.npy",BREAKOUT_KEYS,"Breakout")):
        shutil.copyfile(verify(folder/name,digest),out/name)
        keys[world] = np.load(out/name)
    for a,data in plans.items():
        for w,q in keys.items():
            states = (data[k] for k in ("sums","counts","high","mapping"))
            data[w+"_route"] = np.stack([reader(*v,q) for v in zip(*states,strict=True)])
        (out/a).mkdir()
        save(out/a/"selection.npz",data)
        print(a,"released",np.flatnonzero(data["cede"])+1,
              "writes",np.bincount(data["writes"],minlength=4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","fresh","parent","cal","veto"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
