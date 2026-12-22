"""Task 00354. Use the same starting bank and update rule as task 00353."""
import argparse
from pathlib import Path

import numpy as np
import torch

import circuit_train as C
from nearby_inputs import SEED


def train(out,vision,discs,relative,end):
    ticks = [t for t in C.SAVES if t<=end]
    folder = out/"Cede"
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        writes,events = f["writes"],f["cede"]
    C.require(len(writes)==end and not events.any(),"Invalid continuation")
    codec,net = C.initial(vision,"cuda")
    learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
    session = C.resume(C.Contexts(learner,n=3),relative)
    info = C.metadata("Cede",source,end)
    info.update(seed=SEED,resume_sha256=C.LIVE,saves=ticks,source_arm="Cede",block=C.B.BLOCK)
    C.archive(folder/"info.json",info,False)
    C.fit(folder,session,base,frames,writes,events,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
