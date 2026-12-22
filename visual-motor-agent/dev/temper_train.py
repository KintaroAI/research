"""Task 00360. A smaller learning rate for an uninterrupted cold start."""
import argparse
from pathlib import Path

import numpy as np
import torch

from resident_train import C,Working,IDLE,LIVE,SEED,SAVES,verify,fit,require

FRAMES = "33de0dcb7bd01afbe8c1d81c4b6ff01d9d8c535d50006fbdb4cedad35c5aac26"
COLD = C.LR/4


class TwoRates(C.vectors.Trainer):
    """Cache the captured GPU update separately for each scalar rate."""
    def use_rate(self,lr):
        group = self.opt.param_groups[0]
        if group["lr"]==lr:
            return
        if not hasattr(self,"graphs"):
            self.graphs = {}
        if self.capture is not None:
            self.graphs[group["lr"]] = (self.capture,self.output)
        group["lr"] = lr
        self.capture,self.output = self.graphs.get(lr,(None,None))


class Temper(Working):
    def __init__(self,learner,prior):
        super().__init__(learner,prior,True)
        self.cold_rate = False
        self.rate_log = []

    def switch(self,j):
        before = self.active
        super().switch(j)
        if j!=before:
            self.cold_rate = self.cold
            self.live.use_rate(COLD if self.cold_rate else C.LR)
        self.rate_log.append(self.cold_rate and j!=IDLE)

    def archive(self,folder):
        super().archive(folder)
        np.save(folder/"cold_rate.npy",np.array(self.rate_log,bool))


def train(out,vision,discs,repack,resident,end):
    ticks = [t for t in SAVES if t<=end]
    folder = out/"Replace"
    frames = np.load(verify(resident/"frames.npy",FRAMES),mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        writes = f["writes"]
    require(len(writes)==end,"Invalid continuation")
    codec,net = C.initial(vision,"cuda")
    learner = TwoRates(codec,net,base,"Vectors",lr=C.LR)
    session = Temper(learner,repack/"Cede")
    info = C.metadata("Replace",source,end)
    info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK,cold_lr=COLD)
    C.archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","repack","resident"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
