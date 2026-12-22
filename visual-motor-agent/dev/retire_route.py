"""Task 00341. At capacity merge two familiar centers after sustained requests."""
import argparse
import json
from pathlib import Path

import numpy as np

from bound_route import DATA,admission
import competition_inputs as I
from competition_route import keys
from cross_data import render
from folio_eval import archive
from priming_audit import require
from stream_live import save
import veto_route as R

ARMS = ("Lower","Higher")


def candidates(calibration,arm):
    a,b = (int(calibration[k]) for k in ("retire","survivor"))
    ratio = calibration["ratio"]
    require(arm in ARMS and 0<=a<3 and 0<=b<3 and a!=b and
            np.isfinite([ratio[a],ratio[b]]).all() and ratio[a]<=ratio[b],
            "Expected a calibrated pair")
    return (a,b) if arm=="Lower" else (b,a)


def merge(sums,counts,high,a,b):
    require(a!=b and counts[a]>0 and counts[b]>0 and
            2*high[a]<=counts[a] and 2*high[b]<=counts[b],"Need two familiar slots")
    for v in (sums,counts,high):
        v[b] += v[a]
        v[a] = 0


def replace(clips,flags,sums,counts,high,previous,ticks,retire,survivor):
    require(len(counts)==3 and (counts>0).all() and len(flags)==ticks[-1]
            and ticks[0]==0 and np.all(np.diff(ticks)>0),"Expected three occupied slots")
    states = [(sums.copy(),counts.copy(),high.copy())]
    chosen = np.empty(len(flags),np.uint8)
    similarity,threshold = np.empty((2,len(flags)))
    requests,held = np.zeros((2,len(flags)),bool)
    streak = commit = 0
    for i,xs in R.batches(clips,len(flags)):
        for t,x in enumerate(xs,i):
            scores = R.similarities(sums,counts,high,x,flags[t])
            j,similarity[t],threshold[t] = admission(scores,previous,sums,counts,flags[t],True,.05)
            if j==R.REFUSE and not commit:
                requests[t] = True
                streak += 1
                if streak==32:
                    merge(sums,counts,high,retire,survivor)
                    j,commit = retire,t+1
                else:
                    held[t] = True
            else:
                streak = 0
            previous = chosen[t] = j
            if j!=R.REFUSE:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[t]
            if t+1 in ticks:
                states.append((sums.copy(),counts.copy(),high.copy()))
    snapshots = {k:np.stack(v) for k,v in zip(("sums","counts","high"),zip(*states),strict=True)}
    return dict(**snapshots,chosen=chosen,similarity=similarity,threshold=threshold,requests=requests,
                held=held,ticks=np.asarray(ticks,np.int64),commit=np.int64(commit),
                retire=np.int64(retire),survivor=np.int64(survivor))


def route(out,vision,letter,parent,start,cal,arms,end):
    calibration = json.loads((out/"calibration.json").read_text())
    clips,flags = R.observed(letter,DATA,R.threshold(cal),end)
    ticks = tuple(t for t in I.SAVES if t<=end)
    plans = {a:replace(clips,flags,*R.opening(start),ticks,*candidates(calibration,a)) for a in arms}
    extra = keys(vision,render(I.exam()["history"].reshape(-1,24,16)))
    archive(out/"letter_keys.npy",extra,False)
    for arm,result in plans.items():
        (out/arm).mkdir(exist_ok=False)
        R.lookup(result,parent,{"E":extra})
        save(out/arm/"selection.npz",result)
        print(arm,"Retire",result["retire"],"commit",result["commit"],
              np.unique(result["chosen"],return_counts=True),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","letter","parent","start","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),default=6000)
    route(**vars(p.parse_args()))
