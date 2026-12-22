"""Task 00366. An observation-driven router from full capacity through reactivation."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil

import numpy as np

from cohere_route import Agreement
from decoy_route import readouts
from guard_route import BLOCK,Guard
from journey_inputs import LENGTH,TICKS
from repack_route import IDLE,R,opening,proposal,queries,require,save


@dataclass
class Decision:
    chosen: int = R.REFUSE
    writes: int = IDLE
    similarity: float = -1.
    threshold: float = R.MATCH
    requests: bool = False
    held: bool = False
    cede: bool = False
    rescued: bool = False
    split: bool = False
    agreement: float = -1.
    required: float = -1.
    rejected: bool = False
    incorporated: bool = False
    promoted: bool = False


class Router:
    """No world, tick, future observation, or evaluation record is required."""
    def __init__(self,initial):
        self.sums,self.counts,self.high,self.mapping,prefix = initial
        require(len(prefix)==31 and len(self.counts)==4 and (self.counts>0).all()
                and np.array_equal(np.sort(self.mapping),np.arange(4)),"Invalid opening")
        self.parent = -1
        self.previous,self.streak = R.REFUSE,0
        self.candidate = Agreement(self.sums.shape[1])
        self.blocks = None
        self.seed_pending = False
        for j in prefix:
            self.sequence(j,False)

    def sequence(self,j,split):
        if j==R.REFUSE:
            self.streak = 0
        elif split:
            self.streak = BLOCK
        else:
            self.streak = self.streak+1 if self.previous==j else 1
        self.previous = j

    def recruit(self,x,d):
        d.requests = d.held = True
        self.candidate.record(x)
        if self.candidate.length<BLOCK:
            return
        parent = int(R.similarities(self.sums,self.counts,self.high,x,True).argmax())
        d.agreement,d.required = self.candidate.compare(self.sums[parent],self.counts[parent])
        if d.agreement<d.required:
            d.rejected = True
            return
        self.parent = int(self.mapping[parent])
        require(self.parent<3 and self.previous==R.REFUSE,"No available parent")
        self.mapping[self.mapping==3] = IDLE
        self.mapping = np.append(self.mapping,np.uint8(3))
        self.sums = np.vstack([self.sums,np.zeros_like(self.sums[:1])])
        self.counts,self.high = np.append(self.counts,0),np.append(self.high,0)
        self.candidate = None
        self.blocks = Guard(self.sums,self.counts,self.high)
        d.chosen,d.split,d.held = 4,True,False
        self.seed_pending = True

    def observe(self,x,flag):
        d = Decision()
        d.chosen,d.similarity,d.threshold,d.rescued = proposal(
            self.sums,self.counts,self.high,x,flag,self.previous)
        if self.candidate is not None:
            if flag and d.chosen==R.REFUSE:
                self.recruit(x,d)
            elif self.candidate.length:
                self.candidate.clear()
        j = d.chosen
        self.sequence(j,d.split)
        private = j!=R.REFUSE and self.mapping[j]<(3 if self.blocks is None else IDLE)
        if private and self.streak>=BLOCK:
            d.writes = int(self.mapping[j])
        if private and (self.blocks is None or d.split):
            self.sums[j] += x
            self.counts[j] += 1
            self.high[j] += flag
            d.incorporated = True
        if self.blocks is not None:
            key = j if d.writes!=IDLE else R.REFUSE
            if key!=self.blocks.current and not d.split:
                self.seed_pending = False
            # Count the first training step for the block boundary, but the
            # initialization signature is already in the committed key.
            d.promoted = self.blocks.observe(key,0. if d.split else x,False if d.split else flag)
            if d.promoted and self.seed_pending:
                self.counts[key] -= 1
                self.seed_pending = False
        return d

    def snapshot(self):
        # Only the audit pads the unused fifth row and inactive working state.
        zero = np.zeros(self.sums.shape[1],np.float32)
        b,c = self.blocks,self.candidate
        pad = 5-len(self.counts)
        return dict(sums=np.pad(self.sums,((0,pad),(0,0))),counts=np.pad(self.counts,(0,pad)),
                    high=np.pad(self.high,(0,pad)),mapping=np.pad(self.mapping,(0,pad),constant_values=R.REFUSE),
                    work=b.work.copy() if b else zero,pending=b.pending.copy() if b else zero,
                    age=b.age if b else 0,flags=b.flags if b else 0,pending_flags=b.pending_flags if b else 0,
                    waiting=c.length if c else 0,agreement_sum=c.buffer.copy() if c else zero)


def advance(clips,flags,initial,ticks):
    session = Router(initial)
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


def route(out,relative,nearby,parent,cal,end):
    clips = np.load(out/"clips.npy",mmap_mode="r")[:end+28]
    loss = np.load(out/"loss.npy")[:end]
    require(loss.shape==(end,2) and np.isfinite(loss).all(),"Invalid recording")
    data = advance(clips,loss.sum(1)>R.threshold(cal),opening(relative),[t for t in TICKS if t<=end])
    keys,files = readouts(nearby,parent)
    for name,_,_ in files:
        shutil.copyfile(nearby/name,out/name)
    queries(data,keys)
    (out/"Journey").mkdir()
    save(out/"Journey/selection.npz",data)
    print("Recruitment",np.flatnonzero(data["split"])+1,"parent",data["parent"],
          "writes",np.bincount(data["writes"],minlength=5),"key blocks",data["promoted"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,LENGTH),required=True)
    route(**vars(p.parse_args()))
