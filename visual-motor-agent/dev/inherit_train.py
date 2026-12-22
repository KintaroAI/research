"""Task 00357. Separate transfer of private values and optimizer history."""
import argparse
from pathlib import Path

import numpy as np
import torch

from inherit_route import ARMS,TICKS
from repack_train import C,SEED,Residents,fit,require


class Trial(Residents):
    def __init__(self,session,arm,base):
        super().__init__(session)
        require(arm in ARMS,"Unknown initialization")
        self.arm = arm
        self.frozen = base["weights"]

    @torch.no_grad()
    def recruit(self,parent):
        super().recruit(parent)
        if self.arm!="Full":
            self.bank.moments[1].zero_()
            self.bank.steps[1].zero_()
        if self.arm=="Base":
            self.bank.values[3].copy_(self.frozen[self.live.ids.cpu()])


def train(out,vision,discs,relative,arms):
    end = TICKS[-1]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    for a in arms:
        folder = out/a
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],TICKS)
            writes,events,owner = f["writes"],f["split"],int(f["parent"])
        require(len(writes)==end and events.sum()==1,"Need exactly one recruitment")
        codec,net = C.initial(vision,"cuda")
        learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
        session = Trial(C.resume(C.Contexts(learner,n=3),relative),a,base)
        info = C.metadata(a,source,end)
        info.update(seed=SEED,resume_sha256=C.LIVE,saves=list(TICKS),source_arm="Cede",block=C.B.BLOCK)
        C.archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,events,owner,TICKS)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
