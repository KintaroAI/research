"""Task 00335. Abstain from writes when an occupied bank has no good match."""
import argparse
import json
from pathlib import Path

import numpy as np

from absence_inputs import CAL, KEYS, verify
from competition_route import keys
from folio_eval import archive
import fourth_eval
from fourth_inputs import SELECTION, LENGTH, SAVES
from priming_audit import require
from spread_inputs import feature
from spread_run import read
from stream_live import save
from suffix_model import WORLDS

REFUSE = 255
MATCH = .50
MARGIN = .05
COURT = {"frames":"cc1bd9c3eecf316b6ed83df5b35441ac919d63af6fa5c35cd998cc797a44d7ea",
         "clips":"bba7a5ccb9dcec31c93c460065e4ff4c25aba295f3159651f483bd4c4d98242a",
         "loss":"a968a04c90d3ada1aa846ee3e8cd3ecfe8caf10bfb301f1e0182ff4d5e9a16db"}
KNOWN = {"clips":"88d1622f5ff90d1d617ccef296eb363ea0a8993de3520f988017026f1fc570c3",
         "loss":"67375ab2fd2541e3ee0baaee18aede6a08966b850ab74fa38858731a222b3bf4"}


def observed(folder,fields,limit,n):
    clips,loss = (np.load(verify(folder/(f+".npy"),fields[f]),mmap_mode="r")
                  for f in ("clips","loss"))
    require(len(loss)>=n and len(clips)>=n+28 and np.isfinite(loss).all(),"Bad recording")
    return clips,loss[:n].sum(1)>limit


def batches(clips,n):
    for a in range(0,n,64):
        i = np.arange(a,min(n,a+64))[:,None]
        yield a,feature(clips[i+4*np.arange(6)])


def similarities(sums,counts,high,x,flag):
    compatible = (counts>0) & ((2*high>counts)==flag)
    score = np.full(len(counts),-np.inf)
    if compatible.any():
        centers = sums[compatible]
        score[compatible] = (centers @ x)/np.linalg.norm(centers,axis=1)
    return score


def choose(scores,previous):
    best = int(scores.argmax())
    maximum = scores[best]
    if maximum<MATCH:
        return REFUSE, maximum if np.isfinite(maximum) else -1.
    if previous!=REFUSE and maximum-scores[previous]<=MARGIN:
        return previous,maximum
    return best,maximum


def advance(clips,flags,sums,counts,high,previous,ticks):
    require(len(flags)==ticks[-1] and ticks[0]==0 and np.all(np.diff(ticks)>0),
            "Inconsistent reading times")
    chosen = np.full(len(flags),REFUSE,np.uint8)
    similarity = np.empty(len(flags))
    snapshots = []
    def store():
        snapshots.append((sums.copy(),counts.copy(),high.copy()))
    store()
    for a,values in batches(clips,len(flags)):
        for t,x in enumerate(values,a):
            scores = similarities(sums,counts,high,x,flags[t])
            j,similarity[t] = choose(scores,previous)
            previous = chosen[t] = j
            if j!=REFUSE:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[t]
            if t+1 in ticks:
                store()
    states = {k:np.stack(v) for k,v in zip(("sums","counts","high"),zip(*snapshots),strict=True)}
    return dict(**states,ticks=np.asarray(ticks,np.int64),chosen=chosen,similarity=similarity)


def diagnostic(prior,limit,sums,counts,high):
    # Independent read-only test on the former training stream. No labels here.
    clips,flags = observed(prior,KNOWN,limit,LENGTH-31)
    best = np.empty(len(flags))
    unit = sums/np.linalg.norm(sums,axis=1,keepdims=True)
    for a,x in batches(clips,len(flags)):
        scores = x @ unit.T
        valid = (2*high>counts)[None,:]==flags[a:a+len(x),None]
        best[a:a+len(x)] = np.where(valid,scores,-1.).max(axis=1)
    return dict(accepted=best>=MATCH,best=best)


def opening(start):
    with np.load(verify(start/"Steady/selection.npz",SELECTION)) as f:
        return (*(f[k][-1].copy() for k in ("sums","counts","high")),int(f["chosen"][-1]))


def lookup(result,parent,extra):
    with np.load(verify(parent/"keys.npz",KEYS)) as cases:
        for w in WORLDS:
            result[w+"_route"] = read(result["sums"],cases[w])
    for w,x in extra.items():
        result[w+"_route"] = read(result["sums"],x)


def threshold(cal):
    return json.loads(verify(cal/"bounds.json",CAL).read_text())["thresholds"]["Maximum"]


def route(out,vision,start,court,parent,cal,prior):
    out.mkdir(exist_ok=True,parents=True)
    limit = threshold(cal)
    state = opening(start)
    save(out/"diagnostic.npz",diagnostic(prior,limit,*state[:3]))
    clips,flags = observed(court,COURT,limit,LENGTH)
    result = advance(clips,flags,*state,SAVES)
    print("Proposals, refusals",np.unique(result["chosen"],return_counts=True),flush=True)
    extra = keys(vision,fourth_eval.visible())
    archive(out/"breakout_keys.npy",extra,False)
    lookup(result,parent,{"Breakout":extra})
    save(out/"selection.npz",result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","start","court","parent","cal","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
