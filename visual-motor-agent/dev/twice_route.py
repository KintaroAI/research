"""Task 00374. One bit remembers a successful exception through the next request block."""
import argparse
from pathlib import Path

import numpy as np

from peak_route import peak
from smooth_route import (Agreement,ARMS,BASE,NAMES,R,TICKS,candidate,isolated,nearest,
                          opening,proposal,release,require,save)


def decision(armed,agreement,required,separate,near,far):
    passed = separate and 2*near<far
    allocate = agreement>=required or (armed and passed)
    return allocate,passed and not allocate


def advance(arm,clips,flags,initial,ticks,frames):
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
    agreement,required,cosine = np.full((3,n),-1.)
    separate = np.zeros(n,bool)
    armed = np.zeros(n,bool)
    ready = False
    near,far = np.full((2,n),-1.)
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
                ready = False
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
                    cosine[i] = nearest(guard.buffer,sums)
                    agreement[i],required[i] = guard.compare(sums[reference],counts[reference])
                    separate[i] = isolated(agreement[i],cosine[i])
                    near[i],far[i] = peak(frames[i:i+32])
                    allocate,ready = decision(ready,agreement[i],required[i],separate[i],near[i],far[i])
                    rejected[i] = not allocate
                    if rejected[i]:
                        held[i] = True
                    else:
                        j = release(sums,counts,high,mapping,option)
                        cede[i] = True
                    waiting = 0
            armed[i] = ready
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
                agreement=agreement,required=required,rejected=rejected,cosine=cosine,isolated=separate,near=near,far=far,armed=armed)


def route(out,fresh,cal,scramble,smooth):
    for name in NAMES:
        source = (smooth if name=="Chunks" else scramble)/name
        folder = out/name
        folder.mkdir(parents=True)
        clips = np.load(source/"clips.npy",mmap_mode="r")
        flags = np.load(source/"loss.npy").sum(1)>R.threshold(cal)
        frames = np.load(source/"frames.npy",mmap_mode="r")
        record = advance("Cede",clips,flags,opening(fresh),list(TICKS),frames)
        save(folder/"selection.npz",record)
        print(name,"Release",np.flatnonzero(record["cede"])+1,"rejected",record["rejected"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","fresh","cal","scramble","smooth"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
