"""Task 00338. Compare a common cutoff with the coherence of the selected slot."""
import argparse
from pathlib import Path

import numpy as np

import competition_inputs as I
from competition_route import keys
from cross_data import render
from folio_eval import archive
from priming_audit import require
from stream_live import save
import veto_route as R

DATA = {"clips":"6eda23cdbf608aec24cceee54dae4e86033f418554af2563290ceb4f0f4ed4b9",
        "loss":"53683af718d1bf53bbb68c3c1654c691659aaea1b7b42169aaf219f24e69d7aa"}


def admission(scores,previous,sums,counts,flag,adaptive,tolerance=0.):
    j,sim = R.choose(scores,previous)
    bound = R.MATCH
    if adaptive and flag and np.isfinite(scores).any():
        best = int(scores.argmax())
        if counts[best]>=32:
            bound = max(bound,float(np.linalg.norm(sums[best])/counts[best])-tolerance)
    return (R.REFUSE if sim<bound else j),sim,bound


def advance(clips,flags,sums,counts,high,previous,ticks,arm,tolerance=0.):
    require(tolerance==0 or (arm=="Spare" and tolerance==.05),"Unsupported tolerance")
    require(arm in ("Fixed","Radius","Spare") and (counts>0).all() and
            len(flags)==ticks[-1] and ticks[0]==0 and np.all(np.diff(ticks)>0),
            "Expected occupied slots and ordered readings")
    free = len(counts)
    if arm=="Spare":
        sums = np.vstack((sums,np.zeros_like(sums[0])))
        counts,high = np.r_[counts,0],np.r_[high,0]
    snapshots = [(sums.copy(),counts.copy(),high.copy())]
    chosen = np.empty(len(flags),np.uint8)
    similarity,threshold = np.empty((2,len(flags)))
    requests,held = np.zeros((2,len(flags)),bool)
    streak = 0
    for a,xx in R.batches(clips,len(flags)):
        for t,x in enumerate(xx,a):
            scores = R.similarities(sums,counts,high,x,flags[t])
            j,similarity[t],threshold[t] = admission(scores,previous,sums,counts,flags[t],
                                                    arm!="Fixed",tolerance)
            if j==R.REFUSE and arm=="Spare" and not counts[free]:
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
                threshold=threshold,requests=requests,held=held)


def route(out,vision,letter,parent,start,cal,arms,end,tolerance=0.):
    out.mkdir(parents=True,exist_ok=True)
    clips,flags = R.observed(letter,DATA,R.threshold(cal),end)
    ticks = tuple(t for t in I.SAVES if t<=end)
    plans = {a:advance(clips,flags,*R.opening(start),ticks,a,tolerance) for a in arms}
    # Readout histories are used only after the entire causal trace is fixed.
    extra = keys(vision,render(I.exam()["history"].reshape(-1,24,16)))
    archive(out/"letter_keys.npy",extra,False)
    for arm,result in plans.items():
        (out/arm).mkdir(exist_ok=False)
        R.lookup(result,parent,{"E":extra})
        save(out/arm/"selection.npz",result)
        print(arm,"Proposals",np.unique(result["chosen"],return_counts=True),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","letter","parent","start","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),default=6000)
    p.add_argument("--tolerance",type=float,choices=(0.,.05),default=0.)
    route(**vars(p.parse_args()))
