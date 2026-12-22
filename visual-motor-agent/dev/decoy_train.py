"""Task 00362. Apply the same specialist and optimizer policy to the new recording."""
import argparse
from pathlib import Path

import numpy as np
import torch

from decoy_inputs import SEED,LENGTH,TICKS
from repack_train import C,Residents,fit,require


def train(out,vision,discs,relative):
    folder = out/"Cede"
    frames = np.load(out/"frames.npy",mmap_mode="r")[:LENGTH+31].copy()
    base,source = C.original(discs,960000)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],TICKS)
        writes,events,owner = f["writes"],f["split"],int(f["parent"])
    require(len(writes)==LENGTH and events.sum()<=1,"Invalid continuation")
    codec,net = C.initial(vision,"cuda")
    learner = C.vectors.Trainer(codec,net,base,"Vectors",lr=C.LR)
    session = Residents(C.resume(C.Contexts(learner,n=3),relative))
    info = C.metadata("Cede",source,LENGTH)
    info.update(seed=SEED,resume_sha256=C.LIVE,saves=list(TICKS),source_arm="Cede",block=C.B.BLOCK)
    C.archive(folder/"info.json",info,False)
    fit(folder,session,base,frames,writes,events,owner,TICKS)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","relative"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
