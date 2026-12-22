"""Task 00342. Resume full learned banks on new material with no new slots."""
import argparse
import json
from pathlib import Path

import numpy as np

from absence_inputs import verify
from bound_route import admission
from folio_eval import archive
from priming_audit import require
import return_inputs as I
from stream_live import save
import veto_route as R

ARMS = ("Three","Four")
CALIBRATION = "cc4cfbd92875d4f9218d598f80b226a1663196c52078262c02ea33691e11c349"
KEYS = "276462b99456dd8c9a8a9a6615f5701d28f653d136a37e4d718a7e36e257de16"
SELECTION = {
    "Higher":"17cbfe37e914142e0fdc584ae494ebcd0881e31371f698e3db9e3c844cccdf30",
    "Lower":"5b68a04bbe79f574d260b3c3b3f9d0316ffb8420370c1517370d406c16473e4c",
    "Spare":"e0c8b677950a26de447d3786ca18506db7be01a73a62681078e9371eb5b78f9d"}


def select(probes,incumbent):
    ratios = []
    for j in (0,2):
        ids = probes["writer"]==j
        mine,other = [probes[k][ids,1].sum(dtype=np.float64) for k in ("self_loss","peer_loss")]
        require(other>=0 and mine>0 and np.isfinite([mine,other]).all(),"Bad calibration")
        ratios.append(float(other/mine))
    retire = (0,2)[int(np.argmin(ratios))]
    return dict(source_arm="Lower" if retire==incumbent else "Higher",ratio=ratios)


def previous(three,four,arm,policy):
    require(arm in ARMS,"Unknown capacity")
    folder,name = (three,policy["source_arm"]) if arm=="Three" else (four,"Spare")
    with np.load(verify(folder/name/"selection.npz",SELECTION[name])) as f:
        return folder/name,name,f["chosen"][-31:].copy(),[f[k][-1].copy() for k in ("sums","counts","high")]


def advance(clips,flags,sums,counts,high,last,ticks):
    require((counts>0).all() and ticks[0]==0 and ticks[-1]==len(flags)
            and np.all(np.diff(ticks)>0),"Need a full bank and ordered schedule")
    states = [(sums.copy(),counts.copy(),high.copy())]
    chosen = np.empty(len(flags),np.uint8)
    similarity,threshold = np.empty((2,len(flags)))
    for a,xx in R.batches(clips,len(flags)):
        for t,x in enumerate(xx,a):
            scores = R.similarities(sums,counts,high,x,flags[t])
            j,similarity[t],threshold[t] = admission(scores,last,sums,counts,flags[t],True,.05)
            last = chosen[t] = j
            if j!=R.REFUSE:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[t]
            if t+1 in ticks:
                states.append((sums.copy(),counts.copy(),high.copy()))
    snapshots = {k:np.stack(v) for k,v in zip(("sums","counts","high"),zip(*states),strict=True)}
    return dict(**snapshots,chosen=chosen,similarity=similarity,threshold=threshold,
                requests=np.zeros(len(flags),bool),held=np.zeros(len(flags),bool),
                ticks=np.asarray(ticks,np.int64))


def route(out,parent,cal,three,four,arms,end):
    with np.load(verify(three/"calibration.npz",CALIBRATION)) as probes:
        incumbent = json.loads((three/"calibration.json").read_text())["retire"]
        policy = select(probes,incumbent)
    archive(out/"policy.json",policy,False)
    loss = np.load(out/"loss.npy")
    clips = np.load(out/"clips.npy",mmap_mode="r")
    require(loss.shape==(I.LENGTH,2) and np.isfinite(loss).all() and
            len(clips)==I.LENGTH+28,"Corrupt stream")
    flags = loss[:end].sum(axis=1)>R.threshold(cal)
    plans = {}
    for arm in arms:
        _,_,prefix,bank = previous(three,four,arm,policy)
        plans[arm] = advance(clips,flags,*bank,int(prefix[-1]),[t for t in I.SAVES if t<=end])
    # Neither saved exam keys nor the four worlds' names enter the writer.
    extra = np.load(verify(three/"letter_keys.npy",KEYS))
    verify(four/"letter_keys.npy",KEYS)
    archive(out/"letter_keys.npy",extra,False)
    for arm,result in plans.items():
        (out/arm).mkdir(exist_ok=False)
        R.lookup(result,parent,{"E":extra})
        save(out/arm/"selection.npz",result)
        print(arm,policy,np.unique(result["chosen"],return_counts=True),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","cal","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
