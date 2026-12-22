"""Task 00355. Pay for a new key and private vector by dropping idle optimizer histories."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import KEYS,verify
from cede_route import EXTRA,BREAKOUT_KEYS
from circuit_route import opening
from nearby_inputs import SAVES
from priming_audit import require
from relative_route import proposal,read_pair
from stream_live import save
import veto_route as R

SOURCE = {
    "frames.npy":"68ebaec3cd3c70e847ab8148442c9eb38ec507a50c0900382b042d214d93320f",
    "clips.npy":"7ffc9cd4d0ac94291accbb8d2f423366797879a8cc42d991f9373ec30d52dce3",
    "loss.npy":"b7468d4f208268ad2d200f29ead0b718de99525e914a25cf948755cc2fe0d41a",
    "stream.npz":"68a4c07dbb6a4a18d7233e818084ace10c49db2c68950b7af2d6970d81d827d4",
}
NEAR = "2cc0596f3516abb3e205d9fb3b1ad91a2be8efbb2f28acd671cab587e3329a08"
IDLE = 4


def advance(clips,flags,initial,ticks):
    sums,counts,high,mapping,prefix = initial
    n = len(flags)
    require(len(prefix)==31 and (counts>0).all() and ticks[0]==0 and ticks[-1]==n,
            "Inconsistent opening")
    chosen,writes = np.full(n,R.REFUSE,np.uint8),np.full(n,IDLE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    requests,held,cede,rescued,split = np.zeros((5,n),bool)
    previous,streak,waiting = R.REFUSE,0,0
    owner = -1
    resident = (0,1,2)
    for j in prefix:
        streak = 0 if j==R.REFUSE else (streak+1 if j==previous else 1)
        previous = j
    def current():
        # Pad only the measurement archive. The reader ignores unused rows.
        k = 5-len(counts)
        return (np.pad(sums,((0,k),(0,0))),np.pad(counts,(0,k)),np.pad(high,(0,k)),
                np.pad(mapping,(0,k),constant_values=R.REFUSE))
    states = [current()]
    for a,xx in R.batches(clips,n):
        for i,x in enumerate(xx,a):
            j,similarity[i],threshold[i],rescued[i] = proposal(sums,counts,high,x,flags[i],previous)
            if owner<0 and flags[i] and j==R.REFUSE:
                waiting += 1
                requests[i] = True
                if waiting<32:
                    held[i] = True
                else:
                    require(i>=31 and (writes[i-31:i]==IDLE).all(),"Busy writer")
                    parent = int(R.similarities(sums,counts,high,x,True).argmax())
                    owner = int(mapping[parent])
                    require(owner in resident,"Cannot copy an inactive parent")
                    resident = (owner,3)
                    mapping[mapping==3] = 4
                    mapping = np.append(mapping,np.uint8(3))
                    sums = np.vstack([sums,np.zeros_like(sums[:1])])
                    counts,high = np.append(counts,0),np.append(high,0)
                    split[i] = True
                    j = 4
            else:
                waiting = 0
            if j==R.REFUSE:
                streak = 0
            else:
                streak = 32 if split[i] else (streak+1 if previous==j else 1)
                if mapping[j] in resident:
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
                split=split,parent=np.int64(owner))


def queries(data,keys):
    for w,q in keys.items():
        states = (data[k] for k in ("sums","counts","high","mapping"))
        pairs = []
        for s,c,h,m in zip(*states,strict=True):
            use = c>0
            pairs.append(read_pair(s[use],c[use],h[use],m[use],q))
        data[w+"_route"],data["original_"+w+"_route"] = np.stack(pairs,axis=1)


def route(out,relative,nearby,parent,cal,end):
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in SOURCE.items():
        shutil.copyfile(verify(nearby/name,digest),out/name)
    clips = np.load(out/"clips.npy",mmap_mode="r")
    flags = np.load(out/"loss.npy")[:end].sum(1)>R.threshold(cal)
    data = advance(clips,flags,opening(relative),[t for t in SAVES if t<=end])
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,world in (("letter_keys.npy",EXTRA,"E"),("breakout_keys.npy",BREAKOUT_KEYS,"Breakout"),
                              ("nearby_keys.npy",NEAR,"F")):
        shutil.copyfile(verify(nearby/name,digest),out/name)
        keys[world] = np.load(out/name)
    queries(data,keys)
    (out/"Cede").mkdir()
    save(out/"Cede/selection.npz",data)
    print("Split",np.flatnonzero(data["split"])+1,"parent",data["parent"],
          "writes",np.bincount(data["writes"],minlength=5))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
