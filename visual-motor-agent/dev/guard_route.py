"""Task 00358. Confirm a block of key contributions after 32 more writes."""
import argparse
from pathlib import Path

import numpy as np

import circuit_route
from priming_audit import require
from relative_route import proposal
import repack_route as RR
import resident_route
from stream_live import save
import veto_route as R

TRACE = {"clips.npy":"a17169452f9e424159dd4dc224f868994f8b7ca95f6c9192a6497dd3f6365ed1",
         "loss.npy":"cb4ceb97555ecbc66e434549f4ca612821d376f0facab3d480dfaf828bce57e1"}
BLOCK = 32


class Guard:
    """Two sums, no frames or individual signatures. The reader sees committed sums."""
    # A new policy may change the first block on the next switch. The
    # in-flight run still uses the width it had when it started.
    next_first = first = BLOCK

    def __init__(self,sums,counts,high):
        self.sums,self.counts,self.high = sums,counts,high
        self.work,self.pending = np.zeros((2,sums.shape[1]),np.float32)
        self.current = R.REFUSE
        self.age = self.flags = self.pending_flags = 0

    def observe(self,j,x,flag):
        if j!=self.current:
            self.current = j
            self.first = self.next_first
            self.work.fill(0)
            self.pending.fill(0)
            self.age = self.flags = self.pending_flags = 0
        if j==R.REFUSE:
            return False
        self.work += x
        self.flags += int(flag)
        self.age += 1
        if self.age < self.first or (self.age-self.first)%BLOCK:
            return False
        promote = self.age > self.first
        if promote:
            self.sums[j] += self.pending
            self.counts[j] += self.promoted_size()
            self.high[j] += self.pending_flags
        self.work,self.pending = self.pending,self.work
        self.work.fill(0)
        self.pending_flags,self.flags = self.flags,0
        return promote

    def promoted_size(self):
        """Size of the pending block just promoted at the current age."""
        return self.first if self.age == self.first + BLOCK else BLOCK


def advance(clips,flags,initial,ticks,eligible):
    sums,counts,high,mapping,prefix = initial
    idle = int(mapping.max())
    n = len(flags)
    require(len(prefix)==31 and ticks[0]==0 and ticks[-1]==n and (counts>0).all()
            and np.array_equal(np.sort(mapping),np.arange(idle+1)),"Invalid opening")
    guard = Guard(sums,counts,high)
    chosen,writes = np.full(n,R.REFUSE,np.uint8),np.full(n,idle,np.uint8)
    similarity,threshold = np.empty((2,n))
    rescued,promoted,incorporated = np.zeros((3,n),bool)
    previous,streak = R.REFUSE,0
    for j in prefix:
        streak = 0 if j==R.REFUSE else (streak+1 if previous==j else 1)
        previous = j

    def snapshot():
        return (sums.copy(),counts.copy(),high.copy(),mapping.copy(),guard.work.copy(),
                guard.pending.copy(),guard.age,guard.flags,guard.pending_flags)

    states = [snapshot()]
    for a,xx in R.batches(clips,n):
        for i,x in enumerate(xx,a):
            j,similarity[i],threshold[i],rescued[i] = proposal(sums,counts,high,x,flags[i],previous)
            streak = 0 if j==R.REFUSE else (streak+1 if j==previous else 1)
            chosen[i] = previous = j
            if streak>=BLOCK:
                writes[i] = mapping[j]
            promoted[i] = guard.observe(j if writes[i] in eligible else R.REFUSE,x,flags[i])
            if promoted[i]:
                # Attribution for the audit only. No future events inform the chooser.
                incorporated[i+1-2*BLOCK:i+1-BLOCK] = True
            if i+1 in ticks:
                states.append(snapshot())
    fields = ("sums","counts","high","mapping","work","pending","age","flags","pending_flags")
    snaps = {k:np.stack(v) for k,v in zip(fields,zip(*states),strict=True)}
    return dict(**snaps,ticks=np.array(ticks,np.int64),chosen=chosen,writes=writes,similarity=similarity,
                threshold=threshold,rescued=rescued,promoted=promoted,incorporated=incorporated)


def run(out,nearby,resident,relative,repack,parent,cal):
    with np.load(RR.verify(parent/"keys.npz",RR.KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,w in (("letter_keys.npy",RR.EXTRA,"E"),("breakout_keys.npy",RR.BREAKOUT_KEYS,"Breakout"),
                          ("nearby_keys.npy",RR.NEAR,"F")):
        keys[w] = np.load(RR.verify(nearby/name,digest))
    for branch,src,hashes,initial,ticks,eligible in (
         ("Arrival",nearby,RR.SOURCE,circuit_route.opening(relative),[0,500,3000,6000],(0,1,2)),
         ("Return",resident,TRACE,resident_route.opening(repack),RR.SAVES,(1,3))):
        clips = np.load(RR.verify(src/"clips.npy",hashes["clips.npy"]),mmap_mode="r")
        loss = np.load(RR.verify(src/"loss.npy",hashes["loss.npy"]))[:ticks[-1]]
        require(loss.shape==(ticks[-1],2) and np.isfinite(loss).all(),"Invalid recording")
        data = advance(clips,loss.sum(1)>R.threshold(cal),initial,ticks,eligible)
        RR.queries(data,keys)
        (out/branch).mkdir(parents=True)
        save(out/branch/"selection.npz",data)
        print(branch,"blocks",data["promoted"].sum(),"key counts",data["counts"][-1],
              "assignments",np.bincount(data["writes"]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","nearby","resident","relative","repack","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
