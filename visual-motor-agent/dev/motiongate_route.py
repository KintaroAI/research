"""Task 00367. Apply the same block agreement test to a moving court."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from cohere_route import Agreement
from relative_route import (ARMS,BASE,BREAKOUT_KEYS,EXTRA,KEYS,R,SAVES,SOURCE,candidate,
                            opening,proposal,read_pair,release,require,save,verify)


def advance(arm,clips,flags,initial,ticks):
    sums,counts,high,mapping,prefix = initial
    n = len(flags)
    require(arm in ARMS and len(prefix)==31 and (counts>0).all()
            and ticks[0]==0 and ticks[-1]==n,"Inconsistent opening")
    chosen = np.full(n,R.REFUSE,np.uint8)
    writes = np.full(n,BASE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    requests,held,cede,rescued = np.zeros((4,n),bool)
    previous,streak,waiting = R.REFUSE,0,0
    guard = Agreement(sums.shape[1])
    rejected = np.zeros(n,bool)
    agreement,required = np.full((2,n),-1.)
    for j in prefix:
        streak = 0 if j==R.REFUSE else (streak+1 if j==previous else 1)
        previous = j
    def current():
        return sums.copy(),counts.copy(),high.copy(),mapping.copy()
    states = [current()]
    for a,xx in R.batches(clips,n):
        for i,x in enumerate(xx,a):
            j,similarity[i],threshold[i],rescued[i] = proposal(sums,counts,high,x,flags[i],previous)
            option = candidate(counts,high,mapping) if arm=="Cede" and flags[i] and j==R.REFUSE else None
            if option is None:
                if waiting:
                    guard.clear()
                waiting = 0
            else:
                guard.record(x)
                requests[i] = True
                waiting += 1
                if waiting<32:
                    held[i] = True
                else:
                    require(i>=31 and (writes[i-31:i]==BASE).all(),"Private writer still active")
                    reference = int(R.similarities(sums,counts,high,x,True).argmax())
                    agreement[i],required[i] = guard.compare(sums[reference],counts[reference])
                    rejected[i] = agreement[i]<required[i]
                    if rejected[i]:
                        held[i] = True
                    else:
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
                threshold=threshold,requests=requests,held=held,cede=cede,writes=writes,rescued=rescued,
                agreement=agreement,required=required,rejected=rejected)


def route(out,cede,fresh,parent,cal,veto,arms,end):
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in SOURCE.items():
        shutil.copyfile(verify(cede/name,digest),out/name)
    flags = np.load(out/"loss.npy")[:end].sum(1)>R.threshold(cal)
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
            pairs = [read_pair(*v,q) for v in zip(*states,strict=True)]
            data[w+"_route"],data["original_"+w+"_route"] = np.stack(pairs,axis=1)
        (out/a).mkdir()
        save(out/a/"selection.npz",data)
        if end==6000 and not data["cede"].any():
            all_flags = np.load(out/"loss.npy").sum(1)>R.threshold(cal)
            later = advance(a,clips,all_flags,opening(fresh),SAVES)
            save(out/a/"extended_route.npz",later)
            print("Decision-only release",np.flatnonzero(later["cede"])+1,flush=True)
        print(a,"released",np.flatnonzero(data["cede"])+1,"rescued",data["rescued"].sum(),
              "writes",np.bincount(data["writes"],minlength=4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","cede","fresh","parent","cal","veto"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
