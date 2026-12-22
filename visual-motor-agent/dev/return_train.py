"""Task 00342. Resume three and four occupied slots without a reset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from absence_train import LR,restore
from folio_eval import archive
from folio_train import initial
from packed_train import Contexts
import return_inputs as I
from return_route import ARMS,previous
from synapse_train import metadata
from trace_train import original
import vectors_train as vectors
from veto_train import fit,writers

DIGEST = {"Spare":"c9c689dee3ab4ee98c1dfa393e1924aed7b7b28c4b0aff8fe09b03bb589c9579",
          "Higher":"626b7db23921510c0f8df5a2e0af942dca59271d21ad87b8d804c271b9fcadb1",
          "Lower":"bfee5d17fd48256b7ff5dd3987fbb05ff673b96fc2e8b194491432196e5fb0c8"}


def setup(out,three,four,source_arm,folder,end):
    policy = json.loads((out/"policy.json").read_text())
    old,name,prefix,centers = previous(three,four,source_arm,policy)
    n = len(centers[1])
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],[t for t in I.SAVES if t<=end])
        for k,v in zip(("sums","counts","high"),centers,strict=True):
            np.testing.assert_array_equal(f[k][0],v,strict=True)
        applied = writers(f["chosen"],prefix,n)
    # This activation sets up the initial execution buffer only. Every update
    # activates its own writer, including after a terminal refusal.
    last = int(prefix[-1]) if prefix[-1]<n else 0
    return old,name,n,last,applied


def train(out,vision,discs,three,four,arm,end):
    folder = out/arm
    old,name,n,last,updates = setup(out,three,four,arm,folder,end)
    frames = np.load(out/"frames.npy",mmap_mode="r")[:end+31].copy()
    base,source = original(discs,960000)
    codec,net = initial(vision,"cuda")
    learner = vectors.Trainer(codec,net,base,"Vectors",lr=LR)
    bank = Contexts(learner,n=n)
    restore(bank,old/"48000.npz",last,DIGEST[name])
    ticks = [t for t in I.SAVES if t<=end]
    info = metadata(arm,source,end)
    info.update(seed=I.SEED,resume_sha256=DIGEST[name],saves=ticks,source_arm=name)
    archive(folder/"info.json",info,False)
    fit(folder,learner,bank,base,frames,updates,last,ticks)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","three","four"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
