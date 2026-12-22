"""Task 00350. Stagger the pending snapshot and the permanent write."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR
import buffer_train as B
from correction_model import check_base
from folio_eval import archive
from folio_train import initial
from fresh_route import schedule
import interleave_inputs as I
from packed_train import Contexts
from priming_audit import require
from stream_live import save
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors

OFFSET = 8
SELECTION = "47f3fcffd7a360eca11a00d12b87236b1fd484ab076e0976baa052e84561c481"
FRAMES = "ce28caa1401f9fea00b3a6dc4e9e44c06c32dca304697e3ffe0bb8a330a4bd02"


class Offset(B.Buffer):
    @torch.no_grad()
    def updated(self,t):
        self.run += 1
        if self.run%B.BLOCK==OFFSET:
            x,y,k = self.pending
            x.copy_(self.live.private)
            y.copy_(self.live.moments)
            k.copy_(self.live.clock)
            size = OFFSET if self.run==OFFSET else B.BLOCK
            require(k.item()==self.bank.steps[self.active].item()+size,"Incorrect pending clock")
            self.ledger.append((t,self.active,B.signature(x.cpu().numpy(),y.cpu().numpy(),k.item())))
        elif self.run%B.BLOCK==0:
            for frozen,waiting in zip((self.bank.values,self.bank.moments,self.bank.steps),
                                      self.pending,strict=True):
                frozen[self.active].copy_(waiting)
                waiting.zero_()


def fit(folder,learner,bank,base,frames,writes,ticks):
    require(len(writes)==len(frames)==ticks[-1] and (writes[:31]==3).all(),"Incomplete history")
    visual = {k:v.cpu() for k,v in learner.codec.state_dict().items()}
    movie = torch.from_numpy(frames).cuda()
    costs = learner.live.new_full((len(frames),2),-1.)
    session = Offset(bank)
    session.snapshot(folder,0,base)
    for t,j in enumerate(writes,1):
        session.switch(int(j))
        if j<3:
            costs[t-1].copy_(learner.step(movie[None,t-32:t]))
            session.updated(t)
        if t in ticks:
            check_base(learner.codec,visual)
            require(learner.count==int((writes[:t]<3).sum()) and torch.isfinite(costs[:t]).all(),
                    "Bad stream updates")
            session.snapshot(folder,t,base)
            print(folder.name,t,learner.count,len(session.ledger),flush=True)
    session.archive(folder)
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    np.savez(folder/"training.npz",sha256=digest,chosen=writes,losses=costs.cpu().numpy())


def proposals(stream,end,ticks):
    with np.load(verify(stream/"selection.npz",SELECTION)) as f:
        require(f["ticks"].tolist()==list(I.SAVES),"Unexpected source snapshots")
        result = {k:x[:end if len(x)==I.LENGTH else len(ticks)] for k,x in f.items()}
    np.testing.assert_array_equal(result["ticks"],ticks)
    return result


def train(out,vision,discs,interleave,end):
    stream = interleave/"Jitter"
    ticks = [t for t in I.SAVES if t<=end]
    folder = out/"Offset"
    folder.mkdir(parents=True)
    decisions = proposals(stream,end,ticks)
    save(folder/"selection.npz",decisions)
    writes = schedule(decisions)
    tape = np.load(verify(stream/"frames.npy",FRAMES),mmap_mode="r")
    base,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
    bank = Contexts(learner,n=3)
    info = metadata("Offset",source,end)
    info.update(seed=I.SEED,resume_sha256=source["sha256"],saves=ticks,
                source_arm="Base",block=B.BLOCK,offset=OFFSET)
    archive(folder/"info.json",info,False)
    fit(folder,learner,bank,base,tape[31:31+end].copy(),writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","interleave"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(16000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
