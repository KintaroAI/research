"""Task 00363. Check the agreement of a block before spending a new slot."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from decoy_inputs import LENGTH,TICKS
from decoy_route import readouts
from repack_route import IDLE,R,opening,proposal,queries,require,save,verify

SOURCE = {
    "stream.npz":"4e4b04c66bfdde108bba334b5f4ca0f72b2f757c71d4e43ff77b0e23fecef8d4",
    "frames.npy":"8cd718214a28148f5ea26da5f87733c34db1cb8f7672dde71862a292f2aae5bf",
    "clips.npy":"f91afc84f5dbbba3fabdd885aaae0fcc1e9749dc6dd6d975085de2a80d695896",
    "loss.npy":"92fb96210def0f4fc32aa1cd779eb34b6223f0ed1e47904cfce767ac60c3915c",
}


class Agreement:
    """Keep only a sum of the current run of refused signatures."""
    def __init__(self,width):
        self.buffer = np.zeros(width,np.float32)
        self.clear()

    def clear(self):
        self.buffer.fill(0)
        self.length = 0

    def record(self,x):
        self.buffer += x
        self.length += 1

    def compare(self,total,count):
        require(self.length==32 and count>0,"Incomplete comparison")
        actual = float(np.linalg.norm(self.buffer))/self.length
        self.clear()
        return actual,float(np.linalg.norm(total))/int(count)


def advance(clips,flags,initial,ticks):
    sums,counts,high,mapping,prefix = initial
    n = len(flags)
    require(len(prefix)==31 and (counts>0).all() and ticks[0]==0 and ticks[-1]==n,
            "Inconsistent opening")
    chosen,writes = np.full(n,R.REFUSE,np.uint8),np.full(n,IDLE,np.uint8)
    similarity,threshold = np.full(n,-1.),np.full(n,R.MATCH)
    requests,held,cede,rescued,split = np.zeros((5,n),bool)
    previous,streak,waiting = R.REFUSE,0,0
    guard = Agreement(sums.shape[1])
    agreement,required = np.full((2,n),-1.)
    rejected = np.zeros(n,bool)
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
                guard.record(x)
                requests[i] = True
                if waiting<32:
                    held[i] = True
                else:
                    require(i>=31 and (writes[i-31:i]==IDLE).all(),"Busy writer")
                    parent = int(R.similarities(sums,counts,high,x,True).argmax())
                    agreement[i],required[i] = guard.compare(sums[parent],counts[parent])
                    rejected[i] = agreement[i]<required[i]
                    waiting = 0
                    if rejected[i]:
                        held[i] = True
                    else:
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
                if waiting:
                    guard.clear()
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
                split=split,parent=np.int64(owner),agreement=agreement,required=required,
                rejected=rejected)


def route(out,relative,nearby,parent,cal,decoy):
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in SOURCE.items():
        shutil.copyfile(verify(decoy/name,digest),out/name)
    clips = np.load(out/"clips.npy",mmap_mode="r")[:LENGTH+28]
    loss = np.load(out/"loss.npy")[:LENGTH]
    data = advance(clips,loss.sum(1)>R.threshold(cal),opening(relative),TICKS)
    keys,files = readouts(nearby,parent)
    for name,_,_ in files:
        shutil.copyfile(nearby/name,out/name)
    queries(data,keys)
    (out/"Cede").mkdir()
    save(out/"Cede/selection.npz",data)
    print("Allocation",np.flatnonzero(data["split"])+1,"parent",data["parent"],
          "updates",np.bincount(data["writes"],minlength=5),"rejected",data["rejected"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal","decoy"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
