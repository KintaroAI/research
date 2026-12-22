"""Task 00365. Train only on observed examples scheduled for each arm."""
import argparse
from pathlib import Path

import numpy as np
import torch

from shuffles_inputs import SEED,LENGTH,TICKS,ARMS
from repack_train import C,Residents,fit,require


def train(out,vision,discs,relative,arms):
    frames = np.load(out/"frames.npy",mmap_mode="r")[:LENGTH+31].copy()
    base,source = C.original(discs,960000)
    for a in arms:
        folder = out/a
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],TICKS)
            writes,events,owner = f["writes"],f["split"],int(f["parent"])
        require(len(writes)==LENGTH and events.sum()<=1,"Invalid continuation")
        codec,net = C.initial(vision,"cuda")
        learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
        session = Residents(C.resume(C.Contexts(learner,n=3),relative))
        info = C.metadata(a,source,LENGTH)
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
