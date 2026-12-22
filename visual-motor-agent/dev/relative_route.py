"""Task 00352. Admit an isolated winner despite weak absolute coherence."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import KEYS,verify
from bound_route import admission
from cede_route import ARMS,BASE,EXTRA,BREAKOUT_KEYS,candidate,opening,reader,release
from fourth_inputs import SAVES
from priming_audit import require
from stream_live import save
import veto_route as R

SOURCE = {
    "frames.npy":"c309327726bf239f6eed023cf9065367aa253076739d96f87018bd04d104a314",
    "clips.npy":"e7462f30723d82dc67e310910bf91c1d7f02bb0dfec14dfffe2b9b9a7c9bec9c",
    "loss.npy":"49bb445f8ba057ea2b32191d68f2bc7454cee5905d3c68eab33ca7bb3ab5f2d6",
    "stream.npz":"d2fcbb3d0628f181dd6c68610f1f17be780238412daebea384219b336b462fb1",
}


def isolated(scores):
    """Scores on the last axis include the familiar competitors."""
    require(scores.shape[-1]>=2,"Need a competing key")
    rival,top = np.moveaxis(np.sort(scores,axis=-1)[...,-2:],-1,0)
    return np.isfinite(rival) & (top>=R.MATCH) & (top>=2*rival)


def proposal(sums,counts,high,x,flag,previous):
    scores = R.similarities(sums,counts,high,x,flag)
    j,sim,cut = admission(scores,previous,sums,counts,flag,True,.05)
    if flag and j==R.REFUSE and sim>=R.MATCH:
        best = int(scores.argmax())
        all_scores = np.maximum(scores,R.similarities(sums,counts,high,x,False))
        if all_scores.argmax()==best and isolated(all_scores):
            return best,sim,cut,True
    return j,sim,cut,False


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
                threshold=threshold,requests=requests,held=held,cede=cede,writes=writes,rescued=rescued)


def read_pair(sums,counts,high,mapping,keys):
    original = reader(sums,counts,high,mapping,keys)
    scores = (keys@sums.T)/np.linalg.norm(sums,axis=1)
    best = scores.argmax(1)
    change = (2*high[best]>counts[best]) & isolated(scores)
    return np.where(change,mapping[best],original),original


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
        print(a,"released",np.flatnonzero(data["cede"])+1,"rescued",data["rescued"].sum(),
              "writes",np.bincount(data["writes"],minlength=4),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","cede","fresh","parent","cal","veto"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
