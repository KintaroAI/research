"""Task 00372. Multiplex the temporary allocation sum with a key confirmation buffer."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from circuit_inputs import SAVES
from journey_route import (BLOCK,Decision,IDLE,R,Router,TICKS,advance,opening,proposal,queries,
                           readouts,require,save)

TAPES = {
    "Circuit": ("fb5389ff393b76aa04459df2846fe9f5ad8eebc23668fe8f0d5da58bb2c0482e",
                "dc0e1d4031d7c43fa46f362d83130714db2b87bac31f24b01c6c155da4cdd60d"),
    "Journey": ("219f11fc4be7150792fcfb2242a57232e55f91f51d3162431b1af5214c04e8e6",
                "ebd7ad604caddeaf4172ed3ab686be4976f33597cf6342546509a5b751a0a1ae"),
}


class Protected(Router):
    """A private writer can use the recruitment buffer only while requests are idle."""
    def __init__(self,initial):
        super().__init__(initial)
        self.holder = R.REFUSE
        self.age = self.flags = 0

    def clear_hold(self):
        if self.age:
            self.candidate.clear()
            self.holder = R.REFUSE
            self.age = self.flags = 0

    def collect(self,key,x,flag):
        require(self.candidate.length==0,"Recruitment in progress")
        if key!=self.holder:
            self.clear_hold()
        if key==R.REFUSE:
            return False
        self.holder = key
        if self.age<BLOCK:
            self.candidate.buffer += x
            self.flags += int(flag)
        self.age += 1
        if self.age<2*BLOCK:
            return False
        self.sums[key] += self.candidate.buffer
        self.counts[key] += BLOCK
        self.high[key] += self.flags
        self.clear_hold()
        return True

    def observe(self,x,flag):
        if self.candidate is None:
            return super().observe(x,flag)
        d = Decision()
        d.chosen,d.similarity,d.threshold,d.rescued = proposal(
            self.sums,self.counts,self.high,x,flag,self.previous)
        j = d.chosen
        if flag and j==R.REFUSE:
            self.clear_hold()
            # The original method handles the whole allocation tick, including key seeding.
            return super().observe(x,flag)
        if self.candidate.length:
            self.candidate.clear()
        self.sequence(j,False)
        if j!=R.REFUSE and self.mapping[j]<3 and self.streak>=BLOCK:
            d.writes = int(self.mapping[j])
        d.promoted = self.collect(j if d.writes!=IDLE else R.REFUSE,x,flag)
        return d

    def snapshot(self):
        data = super().snapshot()
        if self.age:
            # Checkpoint representation only. Both modes use the same array at runtime.
            data.update(age=self.age,flags=self.flags,work=self.candidate.buffer.copy())
            data["agreement_sum"].fill(0)
        return data


def protected(clips,flags,initial,ticks):
    session = Protected(initial)
    n = len(flags)
    require(ticks[0]==0 and ticks[-1]==n,"Bad horizon")
    fields = {k:np.zeros(n,np.uint8 if v.type is int else v.type)
              for k,v in Decision.__dataclass_fields__.items()}
    archive = [session.snapshot()]
    for start,xx in R.batches(clips,n):
        for i,x in enumerate(xx,start):
            d = session.observe(x,flags[i])
            for k,v in vars(d).items():
                fields[k][i] = v
            if d.promoted:
                # Only the audit attribute is retrospective.
                fields["incorporated"][i+1-2*BLOCK:i+1-BLOCK] = True
            if i+1 in ticks:
                archive.append(session.snapshot())
    arrays = {k:np.stack([a[k] for a in archive]) for k in archive[0]}
    return dict(**fields,**arrays,ticks=np.asarray(ticks,np.int64),parent=np.int64(session.parent))


def route(out,relative,nearby,parent,cal,journey,circuit):
    keys,_ = readouts(nearby,parent)
    for name,folder,ticks in (("Circuit",circuit,SAVES),("Journey",journey,TICKS)):
        clip_sha,loss_sha = TAPES[name]
        clips = np.load(verify(folder/"clips.npy",clip_sha),mmap_mode="r")
        flags = np.load(verify(folder/"loss.npy",loss_sha))[:ticks[-1]].sum(1)>R.threshold(cal)
        trials = [(name,protected)]
        if name=="Circuit":
            trials.append(("Original",advance))
        for arm,run in trials:
            data = run(clips,flags,opening(relative),ticks)
            queries(data,keys)
            (out/arm).mkdir(parents=True)
            save(out/arm/"selection.npz",data)
            print(arm,"allocation",np.flatnonzero(data["split"])+1,
                  "added",data["incorporated"].sum(),"confirmed",data["promoted"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal","journey","circuit"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
