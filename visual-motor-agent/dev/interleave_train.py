"""Task 00348. Train in one pass on each schedule, using the same initial predictor."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_train import LR
import buffer_train as B
from folio_eval import archive
from folio_train import initial
from fresh_route import schedule
from fresh_train import fit
import interleave_inputs as I
from packed_train import Contexts
from priming_audit import require
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors


def train(out,vision,discs,arms,end):
    base,source = original(discs,960000)
    ticks = [t for t in I.SAVES if t<=end]
    for arm in arms:
        folder = out/arm
        tape = np.load(folder/"frames.npy",mmap_mode="r")
        require(len(tape)==I.LENGTH+31 and not tape[:31].any(),"Recording padding error")
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["ticks"],ticks)
            writes = schedule(dict(f))
        codec,net = initial(vision,"cuda")
        learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
        bank = Contexts(learner,n=3)
        info = metadata(arm,source,end)
        info.update(seed=I.SEED,resume_sha256=source["sha256"],saves=ticks,source_arm="Base",block=B.BLOCK)
        archive(folder/"info.json",info,False)
        fit(folder,learner,bank,base,tape[31:31+end].copy(),writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=I.ARMS,required=True)
    p.add_argument("--end",type=int,choices=(16000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
