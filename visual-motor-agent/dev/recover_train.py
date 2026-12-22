"""Task 00375. Continue the original three-writer optimizer after the ordering test."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cede_train import (B,BASE,LIVE,LR,Contexts,archive,fit,initial,metadata,original,require,resume,vectors)
from recover_inputs import END,TICKS as SAVES
from smooth_inputs import SEED


def train(out,vision,discs,fresh,arms,end):
    ticks = [t for t in SAVES if t<=end]
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    for arm in arms:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes,events = f["writes"],f["cede"]
        require(len(writes)==end,"Mismatched trajectory")
        codec,net = initial(vision,"cuda")
        learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
        session = resume(Contexts(learner,n=BASE),fresh)
        info = metadata(arm,source,end)
        info.update(seed=SEED,resume_sha256=LIVE,saves=ticks,source_arm="Empty",block=B.BLOCK)
        archive(folder/"info.json",info,False)
        fit(folder,session,base,frames,writes,events,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","fresh"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=("Cede",),required=True)
    p.add_argument("--end",type=int,choices=(END,),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
