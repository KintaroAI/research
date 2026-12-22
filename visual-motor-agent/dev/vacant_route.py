"""Task 00336. Reserve a private slot for 32 consecutive requests."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from folio_eval import archive
from fourth_inputs import LENGTH, SAVES
from priming_audit import require
from stream_live import save
import veto_route as R

BREAKOUT_KEYS = "98c60206f83ddbebbf9bcf2d1770923933c241b1bf1a6c1a365cdedea6c94fca"


def recruit(clips,flags,sums,counts,high,previous,ticks):
    require(len(flags)==ticks[-1] and ticks[0]==0 and np.all(np.diff(ticks)>0)
            and (counts>0).all(), "Need an occupied parent bank")
    free = len(counts)
    sums = np.vstack((sums,np.zeros_like(sums[0])))
    counts,high = np.r_[counts,0],np.r_[high,0]
    chosen = np.empty(len(flags),np.uint8)
    similarity = np.empty(len(flags))
    requests,held = np.zeros((2,len(flags)),bool)
    snapshots = [(sums.copy(),counts.copy(),high.copy())]
    streak = 0
    for a,values in R.batches(clips,len(flags)):
        for t,x in enumerate(values,a):
            scores = R.similarities(sums,counts,high,x,flags[t])
            j,similarity[t] = R.choose(scores,previous)
            if j==R.REFUSE and not counts[free]:
                j = free
                requests[t] = True
                streak += 1
                held[t] = streak<32
            else:
                streak = 0
            previous = chosen[t] = j
            if not held[t] and j!=R.REFUSE:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[t]
            if t+1 in ticks:
                snapshots.append((sums.copy(),counts.copy(),high.copy()))
    states = {k:np.stack(v) for k,v in zip(("sums","counts","high"),zip(*snapshots),strict=True)}
    return dict(**states,ticks=np.asarray(ticks,np.int64),chosen=chosen,similarity=similarity,
                requests=requests,held=held)


def route(out,start,court,parent,cal,veto):
    out.mkdir(parents=True,exist_ok=True)
    clips,flags = R.observed(court,R.COURT,R.threshold(cal),LENGTH)
    result = recruit(clips,flags,*R.opening(start),SAVES)
    # The additional open keys are used only after all writer choices are fixed.
    extra = np.load(verify(veto/"breakout_keys.npy",BREAKOUT_KEYS))
    archive(out/"breakout_keys.npy",extra,False)
    R.lookup(result,parent,{"Breakout":extra})
    save(out/"selection.npz",result)
    print("Proposals, refusals",np.unique(result["chosen"],return_counts=True))
    print("Committed at",np.flatnonzero(result["requests"] & ~result["held"])+1)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","start","court","parent","cal","veto"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
