"""Task 00361. Hold the parent clock fixed with zero or one learned moment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from inherit_route import TICKS,RR
from moments_route import ARMS
from repack_train import C,SEED,Residents,fit,require


class Transfer(Residents):
    def __init__(self,session,arm):
        super().__init__(session)
        require(arm in ARMS,"Unexpected policy")
        self.arm = arm

    @torch.no_grad()
    def recruit(self,parent):
        super().recruit(parent)
        self.bank.moments[1,0].zero_()
        if self.arm=="Clock":
            self.bank.moments[1,1].zero_()


def train(out,vision,discs,relative,nearby,arms):
    end = TICKS[-1]
    frames = np.load(RR.verify(nearby/"frames.npy",RR.SOURCE["frames.npy"]),mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    for a in arms:
        folder = out/a
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],TICKS)
            writes,events,owner = f["writes"],f["split"],int(f["parent"])
        require(len(writes)==end and events.sum()==1,"Expected exactly one recruitment")
        codec,net = C.initial(vision,"cuda")
        learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
        session = Transfer(C.resume(C.Contexts(learner,n=3),relative),a)
        info = C.metadata(a,source,end)
        info.update(seed=SEED,resume_sha256=C.LIVE,saves=list(TICKS),source_arm="Cede",block=C.B.BLOCK)
        C.archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,events,owner,TICKS)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative","nearby"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
