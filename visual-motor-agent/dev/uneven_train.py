"""Task 00364. Reuse instant and reduced cold starts on unequal visits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from temper_train import C,Working,Temper,TwoRates,LIVE,SAVES,COLD,require,fit
from uneven_route import ARMS
from uneven_inputs import SEED


class Standard(Working):
    def archive(self,folder):
        super().archive(folder)
        np.save(folder/"cold_rate.npy",np.zeros(self.length,bool))


def train(out,vision,discs,repack,arms,end):
    ticks = [t for t in SAVES if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    previous = None
    for a in arms:
        folder = out/a
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes = f["writes"]
        require(len(writes)==end,"Invalid schedule")
        if previous is not None:
            np.testing.assert_array_equal(previous,writes,strict=True)
        previous = writes
        codec,net = C.initial(vision,"cuda")
        if a=="Quarter":
            learner = TwoRates(codec,net,base,"Vectors",lr=C.LR)
            session = Temper(learner,repack/"Cede")
        else:
            learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
            session = Standard(learner,repack/"Cede",True)
            session.length = len(writes)
        info = C.metadata(a,source,end)
        info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK,
                    cold_lr=COLD if a=="Quarter" else C.LR)
        C.archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","repack"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
