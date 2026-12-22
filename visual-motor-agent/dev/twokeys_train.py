"""Task 00344. Preserve the three-slot buffered learner behind four keys."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from absence_inputs import verify
from absence_train import LR,restore
import buffer_train as B
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
import return_inputs as I
from return_route import previous as inherited
from return_train import DIGEST
from synapse_train import metadata
from trace_train import original
from twokeys_route import MAPPING,schedule
import vectors_train as vectors


def setup(out,folder,three,four,end):
    policy = json.loads((out/"policy.json").read_text())
    old,name,prefix,_ = inherited(three,four,"Three",policy)
    _,_,probes,_ = inherited(three,four,"Four",policy)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],[t for t in I.SAVES if t<=end])
        np.testing.assert_array_equal(f["mapping"],MAPPING,strict=True)
        writes = schedule(f["chosen"],probes)
    return old,name,int(prefix[-1]),writes


def train(out,previous,vision,discs,three,four,end):
    folder = out/"Split"
    old,name,last,writes = setup(out,folder,three,four,end)
    frames = np.load(verify(previous/"frames.npy",B.FRAMES),mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
    bank = Contexts(learner,n=3)
    restore(bank,old/"48000.npz",last,DIGEST[name])
    ticks = [t for t in I.SAVES if t<=end]
    info = metadata("Split",source,end)
    info.update(seed=I.SEED,resume_sha256=DIGEST[name],saves=ticks,source_arm=name,block=B.BLOCK)
    archive(folder/"info.json",info,False)
    B.fit(folder,learner,bank,base,frames,writes,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","previous","vision","discs","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
